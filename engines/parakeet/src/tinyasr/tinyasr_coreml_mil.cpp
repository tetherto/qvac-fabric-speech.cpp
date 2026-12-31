#include "tinyasr/tinyasr_coreml_mil.h"
#include "tinyasr/tinyasr_ops.h"

#include "ggml-backend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <sys/stat.h>
#endif

namespace parakeet::tinyasr::detail {

uint16_t tinyasr_f32_to_f16(float value, bool reject_nan) {
    if (std::isnan(value)) {
        if (reject_nan) {
            throw std::runtime_error("tinyasr coreml mil: NaN weight or constant value");
        }
        return 0;
    }
    if (!std::isfinite(value)) {
        value = (value > 0.0f) ? 65504.0f : -65504.0f;
    } else if (value > 65504.0f) {
        value = 65504.0f;
    } else if (value < -65504.0f) {
        value = -65504.0f;
    }
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp  = (bits >> 23) & 0xffu;
    uint32_t mant = bits & 0x7fffffu;
    const int32_t half_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (half_exp >= 31) return static_cast<uint16_t>(sign | 0x7bffu);
    if (half_exp <= 0) {
        if (half_exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - half_exp);
        uint32_t rounded = mant >> shift;
        const uint32_t halfway = 1u << (shift - 1);
        const uint32_t rem = mant & ((halfway << 1) - 1u);
        if (rem > halfway || (rem == halfway && (rounded & 1u) != 0)) {
            ++rounded;
        }
        return static_cast<uint16_t>(sign | rounded);
    }
    uint32_t rounded = mant + 0xfffu + ((mant >> 13) & 1u);
    if ((rounded & 0x800000u) != 0) {
        rounded = 0;
        if (half_exp + 1 >= 31) return static_cast<uint16_t>(sign | 0x7bffu);
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(half_exp + 1) << 10));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(half_exp) << 10) | (rounded >> 13));
}

float tinyasr_f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int shift = 0;
            uint32_t m = mant;
            do { m <<= 1; ++shift; } while ((m & 0x400u) == 0);
            bits = sign | (static_cast<uint32_t>(127 - 15 - shift + 1) << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (exp == 0x1fu) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

namespace {

[[noreturn]] void fail(const std::string & msg) {
    throw std::runtime_error("tinyasr coreml mil: " + msg);
}

inline uint16_t f32_to_f16(float value) {
    return tinyasr_f32_to_f16(value, /*reject_nan=*/true);
}

void check_cancelled(CoremlCancelFn cancel_fn, void * cancel_ctx) {
    if (cancel_fn && cancel_fn(cancel_ctx)) {
        fail("Core ML generation abandoned");
    }
}

// Read any ggml weight tensor (host or device, quantized or F16/F32) into host F32.
std::vector<float> read_ggml_f32(const ggml_tensor * t) {
    if (!t) fail("null weight tensor");
    const size_t nbytes = ggml_nbytes(t);
    const int64_t nelem = ggml_nelements(t);
    std::vector<uint8_t> raw(nbytes);
    if (nbytes > 0) {
        ggml_backend_tensor_get(t, raw.data(), 0, nbytes);
    }
    std::vector<float> out(static_cast<size_t>(nelem));
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(out.data(), raw.data(), static_cast<size_t>(nelem) * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(raw.data()), out.data(), nelem);
    } else {
        const auto * traits = ggml_get_type_traits(t->type);
        if (!traits || !traits->to_float) {
            fail(std::string("cannot dequantize tensor of type ") + ggml_type_name(t->type));
        }
        const int64_t cols = t->ne[0];
        const int64_t rows = nelem / cols;
        const size_t row_bytes = ggml_row_size(t->type, cols);
        for (int64_t r = 0; r < rows; ++r) {
            traits->to_float(raw.data() + static_cast<size_t>(r) * row_bytes,
                             out.data() + static_cast<size_t>(r) * static_cast<size_t>(cols),
                             cols);
        }
    }
    return out;
}

std::vector<float> make_chunk_scale_f32(const std::vector<float> & dw_s_host, int C, int K, int T) {
    std::vector<float> out(static_cast<size_t>(C) * static_cast<size_t>(T), 1.0f);
    const float * left_edge  = dw_s_host.data();
    const float * right_edge = dw_s_host.data() + static_cast<size_t>(C) * static_cast<size_t>(K);
    for (int c = 0; c < C; ++c) {
        float * dst = out.data() + static_cast<size_t>(c) * static_cast<size_t>(T);
        const float * le = left_edge  + static_cast<size_t>(c) * static_cast<size_t>(K);
        const float * re = right_edge + static_cast<size_t>(c) * static_cast<size_t>(K);
        if (T < K) {
            for (int t = 0; t < T; ++t) {
                dst[t] = 1.0f + le[t] + re[K - T + t];
            }
        } else {
            for (int t = 0; t < K; ++t) {
                dst[t] += le[t];
                dst[T - K + t] += re[t];
            }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// MILBlob v2 accumulator (weights/weight.bin)
// ---------------------------------------------------------------------------
class BlobStore {
public:
    static constexpr uint64_t kAlign = 64;
    static constexpr uint64_t kHeaderBytes = 64;
    static constexpr uint64_t kMetaBytes = 64;
    static constexpr uint32_t kVersion = 2;
    static constexpr uint32_t kSentinel = 0xDEADBEEFu;
    static constexpr uint32_t kDtypeFloat16 = 1;

    uint64_t add_fp16(const std::vector<float> & vals) {
        const uint64_t meta_off = align_up(cur_end_);
        const uint64_t data_off = meta_off + kMetaBytes;
        const uint64_t data_bytes = static_cast<uint64_t>(vals.size()) * sizeof(uint16_t);
        Entry e;
        e.meta_offset = meta_off;
        e.data_offset = data_off;
        e.fp16.resize(vals.size());
        for (size_t i = 0; i < vals.size(); ++i) {
            e.fp16[i] = f32_to_f16(vals[i]);
        }
        cur_end_ = data_off + data_bytes;
        entries_.push_back(std::move(e));
        return meta_off;
    }

    uint64_t write_file(const std::string & path) const {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out) fail("cannot open weight.bin for writing: " + path);

        const uint64_t total_size = align_up(cur_end_);
        uint8_t header[kHeaderBytes] = {};
        put_u32(header + 0, static_cast<uint32_t>(entries_.size()));
        put_u32(header + 4, kVersion);
        out.write(reinterpret_cast<const char *>(header), sizeof(header));
        uint64_t pos = kHeaderBytes;

        static const uint8_t kZeros[kAlign] = {};
        auto pad_to = [&](uint64_t target) {
            while (pos < target) {
                const size_t n = static_cast<size_t>(std::min<uint64_t>(kAlign, target - pos));
                out.write(reinterpret_cast<const char *>(kZeros), static_cast<std::streamsize>(n));
                pos += n;
            }
        };

        for (const Entry & e : entries_) {
            pad_to(e.meta_offset);
            const uint64_t data_bytes = static_cast<uint64_t>(e.fp16.size()) * sizeof(uint16_t);
            uint8_t meta[kMetaBytes] = {};
            put_u32(meta + 0, kSentinel);
            put_u32(meta + 4, kDtypeFloat16);
            put_u64(meta + 8, data_bytes);
            put_u64(meta + 16, e.data_offset);
            out.write(reinterpret_cast<const char *>(meta), sizeof(meta));
            pos += kMetaBytes;
            if (data_bytes > 0) {
                out.write(reinterpret_cast<const char *>(e.fp16.data()),
                          static_cast<std::streamsize>(data_bytes));
                pos += data_bytes;
            }
        }
        pad_to(total_size);
        if (!out) fail("write failed on weight.bin: " + path);
        return total_size;
    }

private:
    struct Entry {
        uint64_t meta_offset = 0;
        uint64_t data_offset = 0;
        std::vector<uint16_t> fp16;
    };

    static uint64_t align_up(uint64_t v) { return (v + kAlign - 1) / kAlign * kAlign; }
    static void put_u32(uint8_t * p, uint32_t v) {
        for (int i = 0; i < 4; ++i) p[i] = static_cast<uint8_t>(v >> (8 * i));
    }
    static void put_u64(uint8_t * p, uint64_t v) {
        for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>(v >> (8 * i));
    }

    uint64_t cur_end_ = kHeaderBytes;
    std::vector<Entry> entries_;
};

// ---------------------------------------------------------------------------
// Minimal zero-dependency Protobuf wire encoder for CoreML6 MILSpec::Program
// ---------------------------------------------------------------------------
struct PbBuf {
    std::string data;

    void varint(uint64_t v) {
        do {
            uint8_t b = static_cast<uint8_t>(v & 0x7fu);
            v >>= 7;
            if (v) b |= 0x80u;
            data.push_back(static_cast<char>(b));
        } while (v);
    }

    void tag(uint32_t fn, uint32_t wt) { varint((static_cast<uint64_t>(fn) << 3) | wt); }
    void f_varint(uint32_t fn, uint64_t v) { tag(fn, 0); varint(v); }
    void f_bytes(uint32_t fn, const std::string & s) {
        tag(fn, 2);
        varint(s.size());
        data.append(s);
    }
    void f_bytes(uint32_t fn, const void * p, size_t n) {
        tag(fn, 2);
        varint(n);
        data.append(static_cast<const char *>(p), n);
    }
    void f_str(uint32_t fn, const std::string & s) { f_bytes(fn, s); }
    void f_packed_varint(uint32_t fn, const std::vector<int64_t> & vals) {
        PbBuf tmp;
        for (int64_t v : vals) tmp.varint(static_cast<uint64_t>(v));
        f_bytes(fn, tmp.data);
    }
    void f_packed_i32(uint32_t fn, const std::vector<int32_t> & vals) {
        PbBuf tmp;
        for (int32_t v : vals) tmp.varint(static_cast<uint64_t>(static_cast<int64_t>(v)));
        f_bytes(fn, tmp.data);
    }
};

// MILSpec::DataType enum values
constexpr uint32_t kMilBool    = 1;
constexpr uint32_t kMilString  = 2;
constexpr uint32_t kMilFloat16 = 10;
constexpr uint32_t kMilInt32   = 23;

// ArrayFeatureType::ArrayDataType enum values
constexpr uint32_t kArrayFloat16 = 65552;

std::string pb_tensor_type(uint32_t dtype, const std::vector<int64_t> & shape) {
    PbBuf tt;
    tt.f_varint(1, dtype);
    if (!shape.empty()) {
        tt.f_varint(2, shape.size());
        for (int64_t d : shape) {
            PbBuf cd;
            cd.f_varint(1, static_cast<uint64_t>(d));
            PbBuf dim;
            dim.f_bytes(1, cd.data);
            tt.f_bytes(3, dim.data);
        }
    }
    PbBuf vt;
    vt.f_bytes(1, tt.data);
    return vt.data;
}

std::string pb_named_value_type(const std::string & name, uint32_t dtype, const std::vector<int64_t> & shape) {
    PbBuf b;
    b.f_str(1, name);
    b.f_bytes(2, pb_tensor_type(dtype, shape));
    return b.data;
}

std::string pb_map_entry(const std::string & key, const std::string & val) {
    PbBuf b;
    b.f_str(1, key);
    b.f_bytes(2, val);
    return b.data;
}

std::string pb_val_str(const std::string & s) {
    PbBuf rs;
    rs.f_str(1, s);
    PbBuf tv;
    tv.f_bytes(4, rs.data);
    PbBuf imm;
    imm.f_bytes(1, tv.data);
    PbBuf v;
    v.f_bytes(2, pb_tensor_type(kMilString, {}));
    v.f_bytes(3, imm.data);
    return v.data;
}

std::string pb_val_bool(bool flag) {
    PbBuf rb;
    rb.f_packed_varint(1, { flag ? 1 : 0 });
    PbBuf tv;
    tv.f_bytes(3, rb.data);
    PbBuf imm;
    imm.f_bytes(1, tv.data);
    PbBuf v;
    v.f_bytes(2, pb_tensor_type(kMilBool, {}));
    v.f_bytes(3, imm.data);
    return v.data;
}

std::string pb_val_bool_vec(const std::vector<bool> & flags) {
    std::vector<int64_t> iv;
    iv.reserve(flags.size());
    for (bool f : flags) iv.push_back(f ? 1 : 0);
    PbBuf rb;
    rb.f_packed_varint(1, iv);
    PbBuf tv;
    tv.f_bytes(3, rb.data);
    PbBuf imm;
    imm.f_bytes(1, tv.data);
    PbBuf v;
    v.f_bytes(2, pb_tensor_type(kMilBool, { static_cast<int64_t>(flags.size()) }));
    v.f_bytes(3, imm.data);
    return v.data;
}

std::string pb_val_i32_scalar(int32_t x) {
    PbBuf ri;
    ri.f_packed_i32(1, { x });
    PbBuf tv;
    tv.f_bytes(2, ri.data);
    PbBuf imm;
    imm.f_bytes(1, tv.data);
    PbBuf v;
    v.f_bytes(2, pb_tensor_type(kMilInt32, {}));
    v.f_bytes(3, imm.data);
    return v.data;
}

std::string pb_val_i32_vec(const std::vector<int32_t> & xs) {
    PbBuf ri;
    ri.f_packed_i32(1, xs);
    PbBuf tv;
    tv.f_bytes(2, ri.data);
    PbBuf imm;
    imm.f_bytes(1, tv.data);
    PbBuf v;
    v.f_bytes(2, pb_tensor_type(kMilInt32, { static_cast<int64_t>(xs.size()) }));
    v.f_bytes(3, imm.data);
    return v.data;
}

std::string pb_val_fp16_scalar(float x) {
    const uint16_t h = f32_to_f16(x);
    PbBuf bv;
    bv.f_bytes(1, &h, sizeof(h));
    PbBuf tv;
    tv.f_bytes(7, bv.data);
    PbBuf imm;
    imm.f_bytes(1, tv.data);
    PbBuf v;
    v.f_bytes(2, pb_tensor_type(kMilFloat16, {}));
    v.f_bytes(3, imm.data);
    return v.data;
}

std::string pb_val_blob_fp16(const std::vector<int64_t> & shape, uint64_t offset) {
    PbBuf bf;
    bf.f_str(1, "@model_path/weights/weight.bin");
    bf.f_varint(2, offset);
    PbBuf v;
    v.f_bytes(2, pb_tensor_type(kMilFloat16, shape));
    v.f_bytes(5, bf.data);
    return v.data;
}

std::string pb_arg_var(const std::string & name) {
    PbBuf bind;
    bind.f_str(1, name);
    PbBuf arg;
    arg.f_bytes(1, bind.data);
    return arg.data;
}

std::string pb_arg_vars(const std::vector<std::string> & names) {
    PbBuf arg;
    for (const std::string & n : names) {
        PbBuf bind;
        bind.f_str(1, n);
        arg.f_bytes(1, bind.data);
    }
    return arg.data;
}

// ---------------------------------------------------------------------------
// High-level ANE MIL Graph Builder (all activations FP16 4D [1, C, H, W])
// ---------------------------------------------------------------------------
struct Var {
    std::string name;
    std::vector<int64_t> shape;
};

class MilBuilder {
public:
    explicit MilBuilder(BlobStore & blobs) : blobs_(blobs) {}

    Var add_input(const std::string & name, const std::vector<int64_t> & shape) {
        inputs_.push_back({ name, shape });
        return { name, shape };
    }

    void add_output(const std::string & public_name, const Var & v) {
        // Rename via identity-free copy only if internal name differs.
        if (v.name == public_name) {
            outputs_.push_back({ public_name, v.shape });
            return;
        }
        // Zero-cost reshape to the identical shape binds the exact public output name.
        std::vector<int32_t> sh;
        sh.reserve(v.shape.size());
        for (int64_t d : v.shape) sh.push_back(static_cast<int32_t>(d));
        const std::string sh_c = const_i32_vec(sh);
        emit_op("reshape",
                { { "x", pb_arg_var(v.name) }, { "shape", pb_arg_var(sh_c) } },
                { { public_name, kMilFloat16, v.shape } });
        outputs_.push_back({ public_name, v.shape });
    }

    std::string next_name(const char * prefix) {
        return std::string(prefix) + "_" + std::to_string(next_id_++);
    }

    // Constants
    std::string const_str(const std::string & s) {
        std::string nm = next_name("cs");
        emit_const(nm, pb_val_str(s), kMilString, {});
        return nm;
    }

    std::string const_bool(bool b) {
        std::string nm = next_name("cb");
        emit_const(nm, pb_val_bool(b), kMilBool, {});
        return nm;
    }

    std::string const_bool_vec(const std::vector<bool> & bs) {
        std::string nm = next_name("cbv");
        emit_const(nm, pb_val_bool_vec(bs), kMilBool, { static_cast<int64_t>(bs.size()) });
        return nm;
    }

    std::string const_i32(int32_t x) {
        std::string nm = next_name("ci");
        emit_const(nm, pb_val_i32_scalar(x), kMilInt32, {});
        return nm;
    }

    std::string const_i32_vec(const std::vector<int32_t> & xs) {
        std::string nm = next_name("civ");
        emit_const(nm, pb_val_i32_vec(xs), kMilInt32, { static_cast<int64_t>(xs.size()) });
        return nm;
    }

    Var const_fp16(float x) {
        std::string nm = next_name("cf");
        emit_const(nm, pb_val_fp16_scalar(x), kMilFloat16, {});
        return { nm, {} };
    }

    Var const_blob(const std::vector<float> & vals, const std::vector<int64_t> & shape) {
        int64_t expected = 1;
        for (int64_t d : shape) expected *= d;
        if (static_cast<int64_t>(vals.size()) != expected) {
            fail("const_blob element count mismatch: got " + std::to_string(vals.size()) +
                 ", expected " + std::to_string(expected));
        }
        const uint64_t off = blobs_.add_fp16(vals);
        std::string nm = next_name("w");
        emit_const(nm, pb_val_blob_fp16(shape, off), kMilFloat16, shape);
        return { nm, shape };
    }

    // Elementwise & math ops
    Var unary(const char * op_type, const Var & x) {
        std::string nm = next_name(op_type);
        emit_op(op_type, { { "x", pb_arg_var(x.name) } }, { { nm, kMilFloat16, x.shape } });
        return { nm, x.shape };
    }

    Var binary(const char * op_type, const Var & a, const Var & b, const std::vector<int64_t> & out_shape) {
        std::string nm = next_name(op_type);
        emit_op(op_type, { { "x", pb_arg_var(a.name) }, { "y", pb_arg_var(b.name) } },
                { { nm, kMilFloat16, out_shape } });
        return { nm, out_shape };
    }

    static std::vector<int64_t> bcast_shape(const std::vector<int64_t> & a, const std::vector<int64_t> & b) {
        if (a.empty()) return b;
        if (b.empty()) return a;
        const size_t n = std::max(a.size(), b.size());
        std::vector<int64_t> out(n, 1);
        for (size_t i = 0; i < n; ++i) {
            const int64_t da = (i < n - a.size()) ? 1 : a[i - (n - a.size())];
            const int64_t db = (i < n - b.size()) ? 1 : b[i - (n - b.size())];
            out[i] = std::max(da, db);
        }
        return out;
    }

    Var add(const Var & a, const Var & b) { return binary("add", a, b, bcast_shape(a.shape, b.shape)); }
    Var sub(const Var & a, const Var & b) { return binary("sub", a, b, bcast_shape(a.shape, b.shape)); }
    Var mul(const Var & a, const Var & b) { return binary("mul", a, b, bcast_shape(a.shape, b.shape)); }

    Var scale(const Var & x, float s) {
        if (s == 1.0f) return x;
        return mul(x, const_fp16(s));
    }

    Var add_scalar(const Var & x, float b) {
        if (b == 0.0f) return x;
        return add(x, const_fp16(b));
    }

    Var relu(const Var & x)    { return unary("relu", x); }
    Var abs_op(const Var & x)  { return unary("abs", x); }
    Var exp_op(const Var & x)  { return unary("exp", x); }
    Var sigmoid(const Var & x) { return unary("sigmoid", x); }
    Var tanh_op(const Var & x) { return unary("tanh", x); }
    Var silu(const Var & x)    { return unary("silu", x); }

    Var log_op(const Var & x, float eps = 1e-6f) {
        std::string nm = next_name("log");
        Var e = const_fp16(eps);
        emit_op("log", { { "x", pb_arg_var(x.name) }, { "epsilon", pb_arg_var(e.name) } },
                { { nm, kMilFloat16, x.shape } });
        return { nm, x.shape };
    }

    Var rsqrt_op(const Var & x, float eps) {
        std::string nm = next_name("rsqrt");
        Var e = const_fp16(eps);
        emit_op("rsqrt", { { "x", pb_arg_var(x.name) }, { "epsilon", pb_arg_var(e.name) } },
                { { nm, kMilFloat16, x.shape } });
        return { nm, x.shape };
    }

    Var clip(const Var & x, float lo, float hi) {
        std::string nm = next_name("clip");
        Var a = const_fp16(lo);
        Var b = const_fp16(hi);
        emit_op("clip",
                { { "x", pb_arg_var(x.name) }, { "alpha", pb_arg_var(a.name) }, { "beta", pb_arg_var(b.name) } },
                { { nm, kMilFloat16, x.shape } });
        return { nm, x.shape };
    }

    Var reduce_mean_axis1(const Var & x) {
        std::string nm = next_name("rmean");
        std::vector<int64_t> out_shape = x.shape;
        out_shape[1] = 1;
        emit_op("reduce_mean",
                {
                    { "x", pb_arg_var(x.name) },
                    { "axes", pb_arg_var(const_i32_vec({ 1 })) },
                    { "keep_dims", pb_arg_var(const_bool(true)) },
                },
                { { nm, kMilFloat16, out_shape } });
        return { nm, out_shape };
    }

    // Overflow-proof FP16 softplus: relu(z) + log(1 + exp(-abs(z)))
    Var softplus_safe(const Var & z) {
        Var zr = relu(z);
        Var za = abs_op(z);
        Var zn = scale(za, -1.0f);
        Var ze = exp_op(zn);
        Var zp = add_scalar(ze, 1.0f);
        Var zl = log_op(zp, 1e-6f);
        return add(zr, zl);
    }

    Var swoosh_l(const Var & x) {
        Var sp = softplus_safe(add_scalar(x, -4.0f));
        Var lin = add_scalar(scale(x, -0.08f), -0.035f);
        return add(sp, lin);
    }

    Var swoosh_r(const Var & x) {
        Var sp = softplus_safe(add_scalar(x, -1.0f));
        Var lin = add_scalar(scale(x, -0.08f), -0.313261687f);
        return add(sp, lin);
    }

    Var swash(const Var & x) {
        Var z = add_scalar(scale(x, 4.0f), -1.0f);
        Var sp = scale(softplus_safe(z), 0.25f);
        Var lin = add_scalar(scale(x, -0.08f), -0.07831542175f);
        return add(sp, lin);
    }

    // Zipformer BiasNorm in FP16 (scaled by 1/4 before squaring so |x - bias| up to 1023
    // never overflows FP16, with strictly normal FP16 epsilon):
    Var bias_norm(const Var & x, const std::vector<float> & bias_f32, float norm_scale) {
        const int64_t C = x.shape[1];
        Var b = const_blob(bias_f32, { 1, C, 1, 1 });
        Var diff = scale(sub(x, b), 0.25f);
        Var sq = mul(diff, diff);
        Var m = reduce_mean_axis1(sq);
        Var inv = rsqrt_op(m, 6.2e-5f);
        Var factor = scale(inv, norm_scale * 0.25f);
        return mul(x, factor);
    }

    // Zapformer RmsNorm in FP16 (scaled before squaring so |x| up to 2047 never
    // overflows FP16 while keeping (eps * k)^2 strictly above FP16 subnormal range):
    Var zap_rms_norm(const Var & x, float norm_scale, float eps) {
        const float k = (eps * 0.125f * eps * 0.125f >= 1e-4f) ? 0.125f : 0.25f;
        Var xs = scale(x, k);
        Var sq = mul(xs, xs);
        Var m = reduce_mean_axis1(sq);
        const float scaled_eps2 = std::max(6.2e-5f, (eps * k) * (eps * k));
        Var inv = rsqrt_op(m, scaled_eps2);
        return mul(x, scale(inv, norm_scale * k));
    }

    // 2D Conv (handles 1x1 linear, 2D subsampling, 2D depthwise, and 1D depthwise along W)
    Var conv2d(const Var & x, const Var & w, const Var * bias,
               int sh, int sw, int pad_top, int pad_bottom, int pad_left, int pad_right,
               int groups = 1) {
        const int64_t N  = x.shape[0];
        const int64_t H  = x.shape[2];
        const int64_t W  = x.shape[3];
        const int64_t OC = w.shape[0];
        const int64_t KH = w.shape[2];
        const int64_t KW = w.shape[3];
        const int64_t OH = (H + pad_top + pad_bottom - KH) / sh + 1;
        const int64_t OW = (W + pad_left + pad_right - KW) / sw + 1;

        std::vector<std::pair<std::string, std::string>> ins = {
            { "x", pb_arg_var(x.name) },
            { "weight", pb_arg_var(w.name) },
            { "strides", pb_arg_var(const_i32_vec({ sh, sw })) },
            { "pad_type", pb_arg_var(const_str("custom")) },
            { "pad", pb_arg_var(const_i32_vec({ pad_top, pad_bottom, pad_left, pad_right })) },
            { "dilations", pb_arg_var(const_i32_vec({ 1, 1 })) },
            { "groups", pb_arg_var(const_i32(groups)) },
        };
        if (bias) {
            ins.push_back({ "bias", pb_arg_var(bias->name) });
        }
        std::string nm = next_name("conv");
        emit_op("conv", ins, { { nm, kMilFloat16, { N, OC, OH, OW } } });
        return { nm, { N, OC, OH, OW } };
    }

    // 1x1 conv for linear(x [1, Cin, H, W], W [Cout, Cin], bias [Cout])
    Var linear_1x1(const Var & x, const ggml_tensor * w_t, const ggml_tensor * b_t = nullptr,
                   float weight_scale = 1.0f, float bias_scale = 1.0f) {
        const int64_t Cin  = w_t->ne[0];
        const int64_t Cout = w_t->ne[1];
        std::vector<float> wf = read_ggml_f32(w_t);
        if (weight_scale != 1.0f) {
            for (float & v : wf) v *= weight_scale;
        }
        Var w = const_blob(wf, { Cout, Cin, 1, 1 });
        if (b_t) {
            std::vector<float> bf = read_ggml_f32(b_t);
            if (bias_scale != 1.0f) {
                for (float & v : bf) v *= bias_scale;
            }
            Var b = const_blob(bf, { Cout });
            return conv2d(x, w, &b, 1, 1, 0, 0, 0, 0, 1);
        }
        return conv2d(x, w, nullptr, 1, 1, 0, 0, 0, 0, 1);
    }

    Var reshape(const Var & x, const std::vector<int64_t> & new_shape) {
        if (x.shape == new_shape) return x;
        std::vector<int32_t> sh;
        sh.reserve(new_shape.size());
        for (int64_t d : new_shape) sh.push_back(static_cast<int32_t>(d));
        std::string nm = next_name("rsh");
        emit_op("reshape",
                { { "x", pb_arg_var(x.name) }, { "shape", pb_arg_var(const_i32_vec(sh)) } },
                { { nm, kMilFloat16, new_shape } });
        return { nm, new_shape };
    }

    Var transpose(const Var & x, const std::vector<int32_t> & perm) {
        std::vector<int64_t> out_shape(perm.size());
        for (size_t i = 0; i < perm.size(); ++i) out_shape[i] = x.shape[static_cast<size_t>(perm[i])];
        std::string nm = next_name("tr");
        emit_op("transpose",
                { { "x", pb_arg_var(x.name) }, { "perm", pb_arg_var(const_i32_vec(perm)) } },
                { { nm, kMilFloat16, out_shape } });
        return { nm, out_shape };
    }

    Var concat(const std::vector<Var> & vs, int32_t axis) {
        if (vs.size() == 1) return vs[0];
        std::vector<int64_t> out_shape = vs[0].shape;
        const size_t ax = static_cast<size_t>(axis);
        out_shape[ax] = 0;
        std::vector<std::string> names;
        names.reserve(vs.size());
        for (const Var & v : vs) {
            out_shape[ax] += v.shape[ax];
            names.push_back(v.name);
        }
        std::string nm = next_name("cat");
        emit_op("concat",
                {
                    { "values", pb_arg_vars(names) },
                    { "axis", pb_arg_var(const_i32(axis)) },
                    { "interleave", pb_arg_var(const_bool(false)) },
                },
                { { nm, kMilFloat16, out_shape } });
        return { nm, out_shape };
    }

    Var slice_axis(const Var & x, int32_t axis, int64_t begin_idx, int64_t end_idx) {
        const size_t rank = x.shape.size();
        const size_t ax = static_cast<size_t>(axis);
        if (begin_idx == 0 && end_idx == x.shape[ax]) return x;
        std::vector<int32_t> b(rank, 0), e(rank, 0);
        std::vector<bool> bm(rank, false), em(rank, false);
        std::vector<int64_t> out_shape = x.shape;
        for (size_t i = 0; i < rank; ++i) {
            if (i == ax) {
                b[i] = static_cast<int32_t>(begin_idx);
                e[i] = static_cast<int32_t>(end_idx);
                out_shape[i] = end_idx - begin_idx;
            } else {
                b[i] = 0;
                e[i] = static_cast<int32_t>(x.shape[i]);
            }
        }
        std::string nm = next_name("sl");
        emit_op("slice_by_index",
                {
                    { "x", pb_arg_var(x.name) },
                    { "begin", pb_arg_var(const_i32_vec(b)) },
                    { "end", pb_arg_var(const_i32_vec(e)) },
                    { "end_mask", pb_arg_var(const_bool_vec(em)) },
                },
                { { nm, kMilFloat16, out_shape } });
        return { nm, out_shape };
    }

    std::vector<Var> split_axis(const Var & x, int32_t axis, const std::vector<int32_t> & sizes) {
        const size_t ax = static_cast<size_t>(axis);
        std::vector<std::tuple<std::string, uint32_t, std::vector<int64_t>>> outs;
        std::vector<Var> res;
        outs.reserve(sizes.size());
        res.reserve(sizes.size());
        for (size_t i = 0; i < sizes.size(); ++i) {
            std::vector<int64_t> sh = x.shape;
            sh[ax] = sizes[i];
            std::string nm = next_name("sp");
            outs.push_back({ nm, kMilFloat16, sh });
            res.push_back({ nm, sh });
        }
        emit_op("split",
                {
                    { "x", pb_arg_var(x.name) },
                    { "axis", pb_arg_var(const_i32(axis)) },
                    { "split_sizes", pb_arg_var(const_i32_vec(sizes)) },
                },
                outs);
        return res;
    }

    Var matmul(const Var & a, const Var & b, bool transpose_x = false, bool transpose_y = false) {
        const size_t r = a.shape.size();
        const int64_t M = transpose_x ? a.shape[r - 1] : a.shape[r - 2];
        const int64_t N = transpose_y ? b.shape[r - 2] : b.shape[r - 1];
        std::vector<int64_t> out_shape = a.shape;
        out_shape[r - 2] = M;
        out_shape[r - 1] = N;
        std::string nm = next_name("mm");
        emit_op("matmul",
                {
                    { "x", pb_arg_var(a.name) },
                    { "y", pb_arg_var(b.name) },
                    { "transpose_x", pb_arg_var(const_bool(transpose_x)) },
                    { "transpose_y", pb_arg_var(const_bool(transpose_y)) },
                },
                { { nm, kMilFloat16, out_shape } });
        return { nm, out_shape };
    }

    Var softmax(const Var & x, int32_t axis) {
        std::string nm = next_name("sm");
        emit_op("softmax",
                { { "x", pb_arg_var(x.name) }, { "axis", pb_arg_var(const_i32(axis)) } },
                { { nm, kMilFloat16, x.shape } });
        return { nm, x.shape };
    }

    // Exact relative-to-absolute position shift in pure ANE shape ops:
    // Input:  [1, H, T_s, seq_len2] where seq_len2 = 2*T_s + left_s - 1
    // Output: [1, H, T_s, k_len]    where k_len = left_s + T_s
    Var rel_pos_shift(const Var & pscores, int64_t T_s, int64_t left_s) {
        if (T_s <= 1) return pscores;
        const int64_t H = pscores.shape[1];
        const int64_t seq_len2 = 2 * T_s + left_s - 1;
        const int64_t k_len = left_s + T_s;
        Var flat = reshape(pscores, { 1, H, 1, T_s * seq_len2 });
        Var sl = slice_axis(flat, 3, T_s - 1, T_s * seq_len2 - 1);
        Var mat = reshape(sl, { 1, H, T_s, seq_len2 - 1 });
        return slice_axis(mat, 3, 0, k_len);
    }

    // Serialize complete CoreML::Specification::Model protobuf (specVersion 7 / CoreML6).
    std::string serialize_model() const {
        PbBuf block;
        for (const auto & o : outputs_) block.f_str(2, o.name);
        for (const std::string & op : ops_) block.f_bytes(3, op);

        PbBuf func;
        for (const auto & inp : inputs_) {
            func.f_bytes(1, pb_named_value_type(inp.name, kMilFloat16, inp.shape));
        }
        func.f_str(2, "CoreML6");
        func.f_bytes(3, pb_map_entry("CoreML6", block.data));

        PbBuf prog;
        prog.f_varint(1, 1);
        prog.f_bytes(2, pb_map_entry("main", func.data));

        auto feat_desc = [](const std::string & name, const std::vector<int64_t> & shape) {
            PbBuf arr;
            arr.f_packed_varint(1, shape);
            arr.f_varint(2, kArrayFloat16);
            PbBuf ft;
            ft.f_bytes(5, arr.data);
            PbBuf fd;
            fd.f_str(1, name);
            fd.f_bytes(3, ft.data);
            return fd.data;
        };

        PbBuf desc;
        for (const auto & inp : inputs_) desc.f_bytes(1, feat_desc(inp.name, inp.shape));
        for (const auto & out : outputs_) desc.f_bytes(10, feat_desc(out.name, out.shape));

        PbBuf model;
        model.f_varint(1, 7); // specificationVersion = 7 (CoreML6 / macOS 13+)
        model.f_bytes(2, desc.data);
        model.f_bytes(502, prog.data);
        return model.data;
    }

private:
    void emit_const(const std::string & name, const std::string & val_bytes,
                    uint32_t dtype, const std::vector<int64_t> & shape) {
        PbBuf op;
        op.f_str(1, "const");
        op.f_bytes(3, pb_named_value_type(name, dtype, shape));
        op.f_bytes(5, pb_map_entry("name", pb_val_str(name)));
        op.f_bytes(5, pb_map_entry("val", val_bytes));
        ops_.push_back(std::move(op.data));
    }

    void emit_op(const char * op_type,
                 const std::vector<std::pair<std::string, std::string>> & ins,
                 const std::vector<std::tuple<std::string, uint32_t, std::vector<int64_t>>> & outs) {
        PbBuf op;
        op.f_str(1, op_type);
        for (const auto & kv : ins) {
            op.f_bytes(2, pb_map_entry(kv.first, kv.second));
        }
        for (const auto & o : outs) {
            op.f_bytes(3, pb_named_value_type(std::get<0>(o), std::get<1>(o), std::get<2>(o)));
        }
        op.f_bytes(5, pb_map_entry("name", pb_val_str(std::get<0>(outs[0]))));
        ops_.push_back(std::move(op.data));
    }

    BlobStore & blobs_;
    std::vector<Var> inputs_;
    std::vector<Var> outputs_;
    std::vector<std::string> ops_;
    uint64_t next_id_ = 0;
};

// ---------------------------------------------------------------------------
// Zipformer2 ANE MIL graph builder
// ---------------------------------------------------------------------------
Var zip_simple_downsample(MilBuilder & b, const Var & x, int ds, const std::vector<float> & ds_w) {
    if (ds <= 1) return x;
    const int64_t C = x.shape[1];
    std::vector<float> dw(static_cast<size_t>(C) * static_cast<size_t>(ds));
    for (int64_t c = 0; c < C; ++c) {
        for (int k = 0; k < ds; ++k) {
            dw[static_cast<size_t>(c) * static_cast<size_t>(ds) + static_cast<size_t>(k)] = ds_w[static_cast<size_t>(k)];
        }
    }
    Var w = b.const_blob(dw, { C, 1, 1, ds });
    return b.conv2d(x, w, nullptr, 1, ds, 0, 0, 0, 0, static_cast<int>(C));
}

Var zip_simple_upsample(MilBuilder & b, const Var & x, int ds) {
    if (ds <= 1) return x;
    const int64_t C = x.shape[1];
    const int64_t T_ds = x.shape[3];
    Var x3 = b.reshape(x, { 1, C, T_ds, 1 });
    std::vector<Var> reps(static_cast<size_t>(ds), x3);
    Var cat = b.concat(reps, 3); // [1, C, T_ds, ds]
    return b.reshape(cat, { 1, C, 1, T_ds * ds });
}

Var zip_convert_channels(MilBuilder & b, const Var & x, int64_t C_out) {
    const int64_t C_in = x.shape[1];
    if (C_out == C_in) return x;
    if (C_out < C_in) {
        return b.slice_axis(x, 1, 0, C_out);
    }
    const int64_t pad_c = C_out - C_in;
    // Constant zero tensor of shape [1, pad_c, 1, T] concatenated along C.
    const int64_t T = x.shape[3];
    std::vector<float> z(static_cast<size_t>(pad_c * T), 0.0f);
    Var zv = b.const_blob(z, { 1, pad_c, 1, T });
    return b.concat({ x, zv }, 1);
}

Var zip_bypass(MilBuilder & b, const Var & orig, const Var & x, const ggml_tensor * scale_t) {
    std::vector<float> sf = read_ggml_f32(scale_t);
    const int64_t C = static_cast<int64_t>(sf.size());
    Var sv = (C == 1) ? b.const_fp16(sf[0]) : b.const_blob(sf, { 1, C, 1, 1 });
    return b.add(orig, b.mul(b.sub(x, orig), sv));
}

Var zip_ffn(MilBuilder & b, const Var & x,
            const ggml_tensor * in_w, const ggml_tensor * in_b,
            const ggml_tensor * out_w, const ggml_tensor * out_b) {
    Var h = b.linear_1x1(x, in_w, in_b);
    h = b.swoosh_l(h);
    return b.linear_1x1(h, out_w, out_b);
}

// Depthwise 1D convolution along W (axis 3) that stays 100% on Apple Neural Engine
// by tiling any kernel width K > 15 (ANE hardware depthwise conv limit) into exact
// <= 15-wide slices summed together.
Var dw_conv1d_ane(MilBuilder & b, const Var & x,
                  const std::vector<float> & w_f32,
                  const std::vector<float> * b_f32,
                  int dim, int K, int pad_l, int pad_r) {
    constexpr int kAneMaxDwKernel = 15;
    if (K <= kAneMaxDwKernel) {
        Var w = b.const_blob(w_f32, { dim, 1, 1, K });
        if (b_f32) {
            Var bv = b.const_blob(*b_f32, { dim });
            return b.conv2d(x, w, &bv, 1, 1, 0, 0, pad_l, pad_r, dim);
        }
        return b.conv2d(x, w, nullptr, 1, 1, 0, 0, pad_l, pad_r, dim);
    }

    Var xp = x;
    if (pad_l > 0 || pad_r > 0) {
        std::vector<Var> pieces;
        if (pad_l > 0) {
            pieces.push_back(b.const_blob(std::vector<float>(static_cast<size_t>(dim) * static_cast<size_t>(pad_l), 0.0f),
                                          { 1, dim, 1, pad_l }));
        }
        pieces.push_back(x);
        if (pad_r > 0) {
            pieces.push_back(b.const_blob(std::vector<float>(static_cast<size_t>(dim) * static_cast<size_t>(pad_r), 0.0f),
                                          { 1, dim, 1, pad_r }));
        }
        xp = b.concat(pieces, 3);
    }
    const int64_t L_pad = xp.shape[3];
    const int64_t T_out = L_pad - K + 1;

    Var acc;
    bool has_acc = false;
    for (int off = 0; off < K; off += kAneMaxDwKernel) {
        const int kt = std::min(kAneMaxDwKernel, K - off);
        std::vector<float> wt(static_cast<size_t>(dim) * static_cast<size_t>(kt));
        for (int c = 0; c < dim; ++c) {
            const float * src = w_f32.data() + static_cast<size_t>(c) * static_cast<size_t>(K) + static_cast<size_t>(off);
            float * dst = wt.data() + static_cast<size_t>(c) * static_cast<size_t>(kt);
            std::memcpy(dst, src, static_cast<size_t>(kt) * sizeof(float));
        }
        Var w_tile = b.const_blob(wt, { dim, 1, 1, kt });
        Var x_tile = b.slice_axis(xp, 3, off, off + T_out + kt - 1);
        Var y_tile;
        if (off == 0 && b_f32) {
            Var bv = b.const_blob(*b_f32, { dim });
            y_tile = b.conv2d(x_tile, w_tile, &bv, 1, 1, 0, 0, 0, 0, dim);
        } else {
            y_tile = b.conv2d(x_tile, w_tile, nullptr, 1, 1, 0, 0, 0, 0, dim);
        }
        acc = has_acc ? b.add(acc, y_tile) : y_tile;
        has_acc = true;
    }
    return acc;
}

Var zip_conv_module(MilBuilder & b, const Var & x, const ZipformerConvWeights & cw,
                    int dim, int kernel, int T_s,
                    const Var & valid_mask, const Var & cc_in, Var & cc_out) {
    const int left_pad = kernel / 2;
    Var proj = b.linear_1x1(x, cw.in_w, cw.in_b); // [1, 2*dim, 1, T_s]
    auto parts = b.split_axis(proj, 1, { dim, dim });
    Var gated = b.mul(parts[0], b.sigmoid(parts[1]));
    gated = b.mul(gated, valid_mask);

    Var x_cat = b.concat({ cc_in, gated }, 3); // [1, dim, 1, left_pad + T_s]
    const int64_t tot = left_pad + T_s;
    cc_out = b.slice_axis(x_cat, 3, tot - left_pad, tot);

    const int kc = static_cast<int>(cw.dw_c_w->ne[0]);
    const std::vector<float> dw_c_w = read_ggml_f32(cw.dw_c_w);
    const std::vector<float> dw_c_b = read_ggml_f32(cw.dw_c_b);
    Var x_causal = dw_conv1d_ane(b, x_cat, dw_c_w, &dw_c_b, dim, kc, 0, 0);

    const int kk = static_cast<int>(cw.dw_k_w->ne[0]);
    const std::vector<float> dw_k_w = read_ggml_f32(cw.dw_k_w);
    const std::vector<float> dw_k_b = read_ggml_f32(cw.dw_k_b);
    Var x_k = dw_conv1d_ane(b, gated, dw_k_w, &dw_k_b, dim, kk, left_pad, left_pad);

    Var cs = b.const_blob(make_chunk_scale_f32(cw.dw_s_host, dim, kernel, T_s), { 1, dim, 1, T_s });
    Var y = b.add(b.mul(x_k, cs), x_causal);
    y = b.swoosh_r(y);
    return b.linear_1x1(y, cw.out_w, cw.out_b);
}

CoremlPackageInfo build_zipformer_mil(const TinyAsrModel & model, MilBuilder & b,
                                      CoremlCancelFn cancel_fn, void * cancel_ctx) {
    const auto & cfg = model.config();
    const auto & sub = model.subsampling();
    if (cfg.n_mels != 80) {
        fail("Core ML Zipformer subsampling requires n_mels == 80");
    }
    const int T_50 = cfg.chunk_frames;
    if (T_50 <= 0 || (T_50 % cfg.output_downsampling_factor) != 0) {
        fail("zipformer chunk_frames must be divisible by output_downsampling_factor");
    }
    for (int s = 0; s < cfg.n_stacks; ++s) {
        const int ds = cfg.downsampling_factor[static_cast<size_t>(s)];
        if (ds <= 0 || (T_50 % ds) != 0 || (cfg.left_context_frames % ds) != 0 ||
            (cfg.left_context_frames / ds) < 1) {
            fail("zipformer stack " + std::to_string(s) + " downsampling factor incompatible with chunk/left_context");
        }
    }
    const int chunk_fbank = 2 * T_50 + 13;
    const int d0 = cfg.encoder_dim[0];

    Var fb_in    = b.add_input("fbank", { 1, 1, chunk_fbank, cfg.n_mels });
    Var lang_emb = b.add_input("lang_emb", { 1, d0, 1, 1 });
    Var cn_in    = b.add_input("cn_cache", { 1, 128, 3, 19 });

    // Conv2dSubsampling
    auto load_conv2d = [&](const ggml_tensor * wt, const ggml_tensor * bt,
                           const Var & inp, int sh, int sw, int ph, int pw, int groups) {
        const int64_t KW = wt->ne[0], KH = wt->ne[1], IC = wt->ne[2], OC = wt->ne[3];
        Var w = b.const_blob(read_ggml_f32(wt), { OC, IC, KH, KW });
        Var bv = b.const_blob(read_ggml_f32(bt), { OC });
        return b.conv2d(inp, w, &bv, sh, sw, ph, ph, pw, pw, groups);
    };

    Var x = load_conv2d(sub.conv0_w, sub.conv0_b, fb_in, 1, 1, 0, 1, 1);
    x = b.swoosh_r(x);
    x = load_conv2d(sub.conv1_w, sub.conv1_b, x, 2, 2, 0, 0, 1);
    x = b.swoosh_r(x);
    x = load_conv2d(sub.conv2_w, sub.conv2_b, x, 1, 2, 0, 0, 1);
    x = b.swoosh_r(x);
    // x: [1, 128, T_50 + 3, 19]
    Var bypass = b.slice_axis(x, 2, 0, T_50);
    Var x_cat = b.concat({ cn_in, x }, 2); // [1, 128, T_50 + 6, 19]
    Var cn_out = b.slice_axis(x_cat, 2, T_50, T_50 + 3);
    b.add_output("cn_cache_out", cn_out);

    Var dw = load_conv2d(sub.cn_dw_w, sub.cn_dw_b, x_cat, 1, 1, 0, 3, 128);
    Var h = b.linear_1x1(dw, sub.cn_pw1_w, sub.cn_pw1_b);
    h = b.swoosh_l(h);
    h = b.linear_1x1(h, sub.cn_pw2_w, sub.cn_pw2_b);
    h = b.add(bypass, h); // [1, 128, T_50, 19]
    // [1, 128, T_50, 19] -> permute [0, 1, 3, 2] -> [1, 128, 19, T_50] -> [1, 2432, 1, T_50]
    Var flat = b.reshape(b.transpose(h, { 0, 1, 3, 2 }), { 1, 128 * 19, 1, T_50 });
    x = b.linear_1x1(flat, sub.out_w, sub.out_b);
    x = b.bias_norm(x, read_ggml_f32(sub.norm_bias), sub.norm_scale);
    x = b.add(x, lang_emb);

    std::vector<Var> stack_outputs;
    stack_outputs.reserve(static_cast<size_t>(cfg.n_stacks));

    for (int s = 0; s < cfg.n_stacks; ++s) {
        check_cancelled(cancel_fn, cancel_ctx);
        const int d = cfg.encoder_dim[static_cast<size_t>(s)];
        const int ds = cfg.downsampling_factor[static_cast<size_t>(s)];
        const int nl = cfg.num_encoder_layers[static_cast<size_t>(s)];
        const int H = cfg.num_heads[static_cast<size_t>(s)];
        const int qd = cfg.query_head_dim[static_cast<size_t>(s)];
        const int vd = cfg.value_head_dim[static_cast<size_t>(s)];
        const int pd = cfg.pos_head_dim[static_cast<size_t>(s)];
        const int kernel = cfg.cnn_module_kernel[static_cast<size_t>(s)];
        const int T_s = T_50 / ds;
        const int left_s = cfg.left_context_frames / ds;
        const int k_len = left_s + T_s;
        const int na_dim = (3 * d) / 4;
        const int conv_pad = kernel / 2;
        const int kv_per_layer = H * qd + na_dim + 2 * H * vd;
        const auto & st = model.zip_stacks()[static_cast<size_t>(s)];

        const std::string sp = "s" + std::to_string(s) + "_";
        Var attn_mask  = b.add_input(sp + "attn_mask",  { 1, 1, 1, k_len });
        Var valid_mask = b.add_input(sp + "valid_mask", { 1, 1, 1, T_s });
        Var kv_in      = b.add_input(sp + "kv_cache",   { 1, static_cast<int64_t>(nl) * kv_per_layer, 1, left_s });
        Var conv_in    = b.add_input(sp + "conv_cache", { 1, static_cast<int64_t>(nl) * 2 * d, 1, conv_pad });

        // Precompute CompactRelPositionalEncoding once for this stack: [seq_len2, pos_dim]
        const int seq_len2 = 2 * T_s + left_s - 1;
        const std::vector<float> pos_emb = compute_compact_rel_pos(cfg.pos_dim, T_s, left_s);

        x = zip_convert_channels(b, x, d);
        Var stack_orig = x;
        if (ds > 1) {
            x = zip_simple_downsample(b, x, ds, st.ds_weights_host);
        }

        std::vector<int32_t> kv_splits(static_cast<size_t>(nl), kv_per_layer);
        std::vector<int32_t> conv_splits(static_cast<size_t>(nl), 2 * d);
        auto kv_layers_in = (nl > 1) ? b.split_axis(kv_in, 1, kv_splits) : std::vector<Var>{ kv_in };
        auto conv_layers_in = (nl > 1) ? b.split_axis(conv_in, 1, conv_splits) : std::vector<Var>{ conv_in };

        std::vector<Var> kv_layers_out;
        std::vector<Var> conv_layers_out;
        kv_layers_out.reserve(static_cast<size_t>(nl));
        conv_layers_out.reserve(static_cast<size_t>(nl));

        for (int l = 0; l < nl; ++l) {
            const auto & ly = st.layers[static_cast<size_t>(l)];
            auto kv_parts = b.split_axis(kv_layers_in[static_cast<size_t>(l)], 1, { H * qd, na_dim, H * vd, H * vd });
            Var ck_in  = kv_parts[0];
            Var cna_in = kv_parts[1];
            Var cv1_in = kv_parts[2];
            Var cv2_in = kv_parts[3];

            auto conv_parts = b.split_axis(conv_layers_in[static_cast<size_t>(l)], 1, { d, d });
            Var cc1_in = conv_parts[0];
            Var cc2_in = conv_parts[1];

            Var src_orig = x;

            // RelPositionMultiheadAttentionWeights
            Var qkp = b.linear_1x1(x, ly.aw_in_w, ly.aw_in_b);
            auto qkp_parts = b.split_axis(qkp, 1, { H * qd, H * qd, H * pd });
            Var q = qkp_parts[0];
            Var k_new = qkp_parts[1];
            Var p = qkp_parts[2];

            Var k_full = b.concat({ ck_in, k_new }, 3); // [1, H*qd, 1, k_len]
            Var ck_out = b.slice_axis(k_full, 3, k_len - left_s, k_len);

            Var qh = b.transpose(b.reshape(q, { 1, H, qd, T_s }), { 0, 1, 3, 2 });      // [1, H, T_s, qd]
            Var kh = b.reshape(k_full, { 1, H, qd, k_len });                            // [1, H, qd, k_len]
            Var scores = b.matmul(qh, kh);                                              // [1, H, T_s, k_len]

            // Precompute pe = aw_pos_w @ pos_emb^T -> [1, H, pd, seq_len2]
            const std::vector<float> pos_w = read_ggml_f32(ly.aw_pos_w); // [H*pd, pos_dim]
            std::vector<float> pe(static_cast<size_t>(H * pd) * static_cast<size_t>(seq_len2), 0.0f);
            for (int r = 0; r < H * pd; ++r) {
                const float * wr = pos_w.data() + static_cast<size_t>(r) * static_cast<size_t>(cfg.pos_dim);
                float * dst = pe.data() + static_cast<size_t>(r) * static_cast<size_t>(seq_len2);
                for (int j = 0; j < seq_len2; ++j) {
                    const float * pr = pos_emb.data() + static_cast<size_t>(j) * static_cast<size_t>(cfg.pos_dim);
                    float acc = 0.0f;
                    for (int k = 0; k < cfg.pos_dim; ++k) acc += wr[k] * pr[k];
                    dst[j] = acc;
                }
            }
            Var pe_c = b.const_blob(pe, { 1, H, pd, seq_len2 });
            Var ph = b.transpose(b.reshape(p, { 1, H, pd, T_s }), { 0, 1, 3, 2 });      // [1, H, T_s, pd]
            Var pscores = b.rel_pos_shift(b.matmul(ph, pe_c), T_s, left_s);             // [1, H, T_s, k_len]
            Var aw = b.softmax(b.add(b.add(scores, pscores), attn_mask), 3);            // [1, H, T_s, k_len]

            // FFN 1
            x = b.add(x, zip_ffn(b, x, ly.ff1_in_w, ly.ff1_in_b, ly.ff1_out_w, ly.ff1_out_b));

            // NonlinAttention (uses head 0 of aw)
            Var na_proj = b.linear_1x1(x, ly.na_in_w, ly.na_in_b);
            auto na_parts = b.split_axis(na_proj, 1, { na_dim, na_dim, na_dim });
            Var xv = b.mul(na_parts[1], b.tanh_op(na_parts[0]));
            Var xv_full = b.concat({ cna_in, xv }, 3);
            Var cna_out = b.slice_axis(xv_full, 3, k_len - left_s, k_len);
            Var aw_h0 = b.slice_axis(aw, 1, 0, 1); // [1, 1, T_s, k_len]
            Var xv_4d = b.reshape(xv_full, { 1, 1, na_dim, k_len });
            Var ctx_na = b.reshape(b.matmul(xv_4d, aw_h0, false, true), { 1, na_dim, 1, T_s });
            x = b.add(x, b.linear_1x1(b.mul(ctx_na, na_parts[2]), ly.na_out_w, ly.na_out_b));

            // SelfAttention 1
            Var v1_new = b.linear_1x1(x, ly.sa1_in_w, ly.sa1_in_b);
            Var v1_full = b.concat({ cv1_in, v1_new }, 3);
            Var cv1_out = b.slice_axis(v1_full, 3, k_len - left_s, k_len);
            Var sa1_ctx = b.reshape(b.matmul(b.reshape(v1_full, { 1, H, vd, k_len }), aw, false, true),
                                    { 1, H * vd, 1, T_s });
            x = b.add(x, b.linear_1x1(sa1_ctx, ly.sa1_out_w, ly.sa1_out_b));

            // Conv 1
            Var cc1_out;
            x = b.add(x, zip_conv_module(b, x, ly.c1, d, kernel, T_s, valid_mask, cc1_in, cc1_out));

            // FFN 2 + mid bypass
            x = b.add(x, zip_ffn(b, x, ly.ff2_in_w, ly.ff2_in_b, ly.ff2_out_w, ly.ff2_out_b));
            x = zip_bypass(b, src_orig, x, ly.byp_mid);

            // SelfAttention 2
            Var v2_new = b.linear_1x1(x, ly.sa2_in_w, ly.sa2_in_b);
            Var v2_full = b.concat({ cv2_in, v2_new }, 3);
            Var cv2_out = b.slice_axis(v2_full, 3, k_len - left_s, k_len);
            Var sa2_ctx = b.reshape(b.matmul(b.reshape(v2_full, { 1, H, vd, k_len }), aw, false, true),
                                    { 1, H * vd, 1, T_s });
            x = b.add(x, b.linear_1x1(sa2_ctx, ly.sa2_out_w, ly.sa2_out_b));

            // Conv 2
            Var cc2_out;
            x = b.add(x, zip_conv_module(b, x, ly.c2, d, kernel, T_s, valid_mask, cc2_in, cc2_out));

            // FFN 3 + BiasNorm + bypass
            x = b.add(x, zip_ffn(b, x, ly.ff3_in_w, ly.ff3_in_b, ly.ff3_out_w, ly.ff3_out_b));
            x = b.bias_norm(x, read_ggml_f32(ly.norm_bias), ly.norm_scale);
            x = zip_bypass(b, src_orig, x, ly.byp);

            kv_layers_out.push_back(b.concat({ ck_out, cna_out, cv1_out, cv2_out }, 1));
            conv_layers_out.push_back(b.concat({ cc1_out, cc2_out }, 1));
        }

        b.add_output(sp + "kv_cache_out", b.concat(kv_layers_out, 1));
        b.add_output(sp + "conv_cache_out", b.concat(conv_layers_out, 1));

        if (ds > 1) {
            x = zip_simple_upsample(b, x, ds);
            x = zip_bypass(b, stack_orig, x, st.comb_scale);
        }
        stack_outputs.push_back(x);
    }

    // Full-dim output combination across stacks
    Var acc = stack_outputs.back();
    int cur_dim = cfg.encoder_dim.back();
    for (int i = cfg.n_stacks - 2; i >= 0; --i) {
        const int d = cfg.encoder_dim[static_cast<size_t>(i)];
        if (d > cur_dim) {
            Var sl = b.slice_axis(stack_outputs[static_cast<size_t>(i)], 1, cur_dim, d);
            acc = b.concat({ acc, sl }, 1);
            cur_dim = d;
        }
    }
    Var enc_out = zip_simple_downsample(b, acc, cfg.output_downsampling_factor, model.zip_out_ds_weights());
    b.add_output("encoder_out", enc_out);

    CoremlPackageInfo info;
    info.arch = Arch::Zipformer;
    info.chunk_fbank_frames = chunk_fbank;
    info.chunk_50hz_frames = T_50;
    info.out_frames = static_cast<int>(enc_out.shape[3]);
    info.encoder_out_dim = static_cast<int>(enc_out.shape[1]);
    info.n_mels = cfg.n_mels;
    info.n_stacks = cfg.n_stacks;
    info.d0 = d0;
    info.cn_pad_h = 3;
    return info;
}

// ---------------------------------------------------------------------------
// Zapformer ANE MIL graph builder
// ---------------------------------------------------------------------------
Var zap_downsample_by(MilBuilder & b, const Var & x, int ds) {
    if (ds <= 1) return x;
    const int64_t C = x.shape[1];
    const int64_t T = x.shape[3];
    // [1, C, 1, T] -> [1, C, T/ds, ds] -> permute [0, 3, 1, 2] -> [1, ds, C, T/ds] -> [1, ds*C, 1, T/ds]
    Var x4 = b.reshape(x, { 1, C, T / ds, ds });
    Var xt = b.transpose(x4, { 0, 3, 1, 2 });
    return b.reshape(xt, { 1, ds * C, 1, T / ds });
}

Var zap_upsample_by(MilBuilder & b, const Var & x, int ds) {
    if (ds <= 1) return x;
    const int64_t C_full = x.shape[1];
    const int64_t T_ds = x.shape[3];
    const int64_t C = C_full / ds;
    Var x4 = b.reshape(x, { 1, ds, C, T_ds });
    Var xt = b.transpose(x4, { 0, 2, 3, 1 });
    return b.reshape(xt, { 1, C, 1, T_ds * ds });
}

Var zap_ffn(MilBuilder & b, const Var & x,
            const ggml_tensor * in_w, const ggml_tensor * in_b,
            const ggml_tensor * out_w, const ggml_tensor * out_b) {
    Var h = b.linear_1x1(x, in_w, in_b);
    h = b.silu(h);
    return b.linear_1x1(h, out_w, out_b);
}

// Drift-free causal weighted mean using host FP64 master sums + in-chunk delta form:
//   running_mean[t] = prev_mean + beta[t] * (cumsum(x)[t] - (t + 1) * prev_mean)
//   chunk_mean      = cumsum(x)[T - 1] / T   (returned to host to update FP64 master sum)
// Eliminates FP16 alpha->1.0 stalling and FTZ beta->0 collapse over long streams.
Var zap_causal_weighted_mean(MilBuilder & b, const Var & x, const Var & utri, const Var & ramp,
                             const ggml_tensor * weights_t,
                             const Var & prev_mean, const Var & beta,
                             Var & chunk_mean_out) {
    const int64_t C = x.shape[1];
    const int64_t T = x.shape[3];
    Var x4 = b.reshape(x, { 1, 1, C, T });
    Var cs = b.reshape(b.matmul(x4, utri), { 1, C, 1, T });
    Var diff = b.sub(cs, b.mul(prev_mean, ramp));
    Var run_mean = b.add(prev_mean, b.mul(diff, beta));
    chunk_mean_out = b.scale(b.slice_axis(cs, 3, T - 1, T), 1.0f / static_cast<float>(T));
    Var w = b.const_blob(read_ggml_f32(weights_t), { 1, C, 1, 1 });
    return b.mul(run_mean, w);
}

CoremlPackageInfo build_zapformer_mil(const TinyAsrModel & model, MilBuilder & b,
                                      CoremlCancelFn cancel_fn, void * cancel_ctx) {
    const auto & cfg = model.config();
    const auto & sub = model.subsampling();
    if (cfg.n_mels != 80) {
        fail("Core ML Zapformer subsampling requires n_mels == 80");
    }
    const int T_50 = cfg.chunk_frames;
    const int lcm_ds = cfg.lcm_downsampling_factor();
    if (T_50 <= 0 || (T_50 % lcm_ds) != 0) {
        fail("zapformer chunk_frames must be divisible by LCM of all downsampling factors and output_downsampling_factor");
    }
    for (int s = 0; s < cfg.n_stacks; ++s) {
        const int ds = cfg.downsampling_factor[static_cast<size_t>(s)];
        if (ds <= 0 || (cfg.left_context_frames % ds) != 0 || (cfg.left_context_frames / ds) < 1) {
            fail("zapformer stack " + std::to_string(s) + " downsampling factor incompatible with left_context");
        }
    }
    const int chunk_fbank = 2 * T_50 + 7;
    const int d0 = static_cast<int>(sub.out_w->ne[1]);

    Var fb_in    = b.add_input("fbank", { 1, 1, chunk_fbank, cfg.n_mels });
    Var lang_emb = b.add_input("lang_emb", { 1, d0, 1, 1 });
    Var cn_in    = b.add_input("cn_cache", { 1, 128, 6, 19 });

    auto load_conv2d = [&](const ggml_tensor * wt, const ggml_tensor * bt,
                           const Var & inp, int sh, int sw, int ph, int pw, int groups) {
        const int64_t KW = wt->ne[0], KH = wt->ne[1], IC = wt->ne[2], OC = wt->ne[3];
        Var w = b.const_blob(read_ggml_f32(wt), { OC, IC, KH, KW });
        Var bv = b.const_blob(read_ggml_f32(bt), { OC });
        return b.conv2d(inp, w, &bv, sh, sw, ph, ph, pw, pw, groups);
    };

    Var x = load_conv2d(sub.conv0_w, sub.conv0_b, fb_in, 1, 1, 0, 1, 1);
    x = b.swash(x);
    x = load_conv2d(sub.conv1_w, sub.conv1_b, x, 2, 2, 0, 0, 1);
    x = b.swash(x);
    x = load_conv2d(sub.conv2_w, sub.conv2_b, x, 1, 2, 0, 0, 1);
    x = b.swash(x);
    // x: [1, 128, T_50, 19]
    Var bypass = x;
    Var x_cat = b.concat({ cn_in, x }, 2); // [1, 128, T_50 + 6, 19]
    Var cn_out = b.slice_axis(x_cat, 2, T_50, T_50 + 6);
    b.add_output("cn_cache_out", cn_out);

    Var dw = load_conv2d(sub.cn_dw_w, sub.cn_dw_b, x_cat, 1, 1, 0, 3, 128);
    Var h = b.linear_1x1(dw, sub.cn_pw1_w, sub.cn_pw1_b);
    h = b.swash(h);
    h = b.linear_1x1(h, sub.cn_pw2_w, sub.cn_pw2_b);
    h = b.add(bypass, h);
    Var flat = b.reshape(b.transpose(h, { 0, 1, 3, 2 }), { 1, 128 * 19, 1, T_50 });
    // Fold 0.15x output scale directly into sub.out weights & bias
    x = b.linear_1x1(flat, sub.out_w, sub.out_b, 0.15f, 0.15f);
    x = b.add(x, lang_emb);

    for (int s = 0; s < cfg.n_stacks; ++s) {
        check_cancelled(cancel_fn, cancel_ctx);
        const int d = cfg.encoder_dim[static_cast<size_t>(s)];
        const int ds = cfg.downsampling_factor[static_cast<size_t>(s)];
        const int nl = cfg.num_encoder_layers[static_cast<size_t>(s)];
        const int H = cfg.num_heads[static_cast<size_t>(s)];
        const int qd = cfg.query_head_dim[static_cast<size_t>(s)];
        const int vd = cfg.value_head_dim[static_cast<size_t>(s)];
        const int pd = cfg.pos_head_dim[static_cast<size_t>(s)];
        const int kernel = cfg.cnn_module_kernel[static_cast<size_t>(s)];
        const bool has_conv = kernel > 0;
        const int conv_pad = has_conv ? (kernel - 1) : 0;
        const int T_s = T_50 / ds;
        const int left_s = cfg.left_context_frames / ds;
        const int k_len = left_s + T_s;
        const int kv_per_layer = H * qd + H * vd;
        const int wm_per_layer = H * vd + (has_conv ? d : 0);
        const auto & st = model.zap_stacks()[static_cast<size_t>(s)];

        const std::string sp = "s" + std::to_string(s) + "_";
        Var attn_mask   = b.add_input(sp + "attn_mask",   { 1, 1, 1, k_len });
        Var valid_mask;
        if (has_conv) {
            valid_mask  = b.add_input(sp + "valid_mask",  { 1, 1, 1, T_s });
        }
        Var wm_beta     = b.add_input(sp + "wm_beta",     { 1, 1, 1, T_s });
        Var norm_beta   = b.add_input(sp + "norm_beta",   { 1, nl, 1, T_s });
        Var kv_in       = b.add_input(sp + "kv_cache",    { 1, static_cast<int64_t>(nl) * kv_per_layer, 1, left_s });
        Var wm_in       = b.add_input(sp + "wm_mean",     { 1, static_cast<int64_t>(nl) * wm_per_layer, 1, 1 });
        Var norm_msq_in = b.add_input(sp + "norm_msq",    { 1, nl, 1, 1 });
        Var conv_in;
        if (has_conv) {
            conv_in = b.add_input(sp + "conv_cache", { 1, static_cast<int64_t>(nl) * d, 1, conv_pad });
        }

        // Upper-triangular cumsum matrix [1, 1, T_s, T_s] and ramp [1, 1, 1, T_s] = 1..T_s
        std::vector<float> utri_f(static_cast<size_t>(T_s * T_s), 0.0f);
        std::vector<float> ramp_f(static_cast<size_t>(T_s), 0.0f);
        for (int i = 0; i < T_s; ++i) {
            ramp_f[static_cast<size_t>(i)] = static_cast<float>(i + 1);
            for (int j = i; j < T_s; ++j) utri_f[static_cast<size_t>(i * T_s + j)] = 1.0f;
        }
        Var utri = b.const_blob(utri_f, { 1, 1, T_s, T_s });
        Var ramp = b.const_blob(ramp_f, { 1, 1, 1, T_s });

        // Precompute AngularFreqBasis [seq_len2, 2*num_freqs]
        const int seq_len2 = 2 * T_s + left_s - 1;
        const std::vector<float> freq_basis = compute_angular_freq_basis(cfg.num_freqs, T_s, left_s);

        x = zap_downsample_by(b, x, ds);
        Var x_orig_fulldim = x;
        const int64_t full_dim = x.shape[1];
        const std::vector<float> proj_f = read_ggml_f32(st.proj_w); // [d, full_dim]
        Var proj_w = b.const_blob(proj_f, { d, full_dim, 1, 1 });
        Var src = b.conv2d(x, proj_w, nullptr, 1, 1, 0, 0, 0, 0, 1);
        Var src_with_bypass = b.scale(src, st.residual_scales[0]);
        src = b.scale(src, st.input_scale);

        auto kv_layers_in = (nl > 1) ? b.split_axis(kv_in, 1, std::vector<int32_t>(static_cast<size_t>(nl), kv_per_layer))
                                     : std::vector<Var>{ kv_in };
        auto wm_layers_in = (nl > 1) ? b.split_axis(wm_in, 1, std::vector<int32_t>(static_cast<size_t>(nl), wm_per_layer))
                                     : std::vector<Var>{ wm_in };
        auto nb_layers    = (nl > 1) ? b.split_axis(norm_beta, 1, std::vector<int32_t>(static_cast<size_t>(nl), 1))
                                     : std::vector<Var>{ norm_beta };
        auto nmsq_layers  = (nl > 1) ? b.split_axis(norm_msq_in, 1, std::vector<int32_t>(static_cast<size_t>(nl), 1))
                                     : std::vector<Var>{ norm_msq_in };
        std::vector<Var> conv_layers_in;
        if (has_conv) {
            conv_layers_in = (nl > 1) ? b.split_axis(conv_in, 1, std::vector<int32_t>(static_cast<size_t>(nl), d))
                                      : std::vector<Var>{ conv_in };
        }

        std::vector<Var> kv_layers_out, wm_layers_out, nmsq_layers_out, conv_layers_out;
        kv_layers_out.reserve(static_cast<size_t>(nl));
        wm_layers_out.reserve(static_cast<size_t>(nl));
        nmsq_layers_out.reserve(static_cast<size_t>(nl));
        if (has_conv) conv_layers_out.reserve(static_cast<size_t>(nl));

        for (int l = 0; l < nl; ++l) {
            const auto & ly = st.layers[static_cast<size_t>(l)];
            auto kv_parts = b.split_axis(kv_layers_in[static_cast<size_t>(l)], 1, { H * qd, H * vd });
            Var ck_in = kv_parts[0];
            Var cv_in = kv_parts[1];

            Var cawm_in, ccwm_in;
            if (has_conv) {
                auto wm_parts = b.split_axis(wm_layers_in[static_cast<size_t>(l)], 1, { H * vd, d });
                cawm_in = wm_parts[0];
                ccwm_in = wm_parts[1];
            } else {
                cawm_in = wm_layers_in[static_cast<size_t>(l)];
            }

            Var src_orig = src;
            Var src_pre_ff1 = src;

            // FFN 1
            src = b.add(src, zap_ffn(b, src, ly.ff1_in_w, ly.ff1_in_b, ly.ff1_out_w, ly.ff1_out_b));

            // MultiheadRelPosGatedSelfAttention
            Var qkp_norm = b.zap_rms_norm(src_pre_ff1, ly.sa_norm_scale, ly.sa_norm_eps);
            // Fold 1/sqrt(qd) directly into the K rows [H*qd .. 2*H*qd) of sa_qkp_w and sa_qkp_b
            const float inv_sq_qd = 1.0f / std::sqrt(static_cast<float>(qd));
            std::vector<float> qkp_w_f = read_ggml_f32(ly.sa_qkp_w);
            std::vector<float> qkp_b_f = read_ggml_f32(ly.sa_qkp_b);
            const int64_t qkp_in_dim = ly.sa_qkp_w->ne[0];
            const int64_t qkp_out_dim = ly.sa_qkp_w->ne[1];
            if (qkp_out_dim != static_cast<int64_t>(H) * (2 * qd + pd)) {
                fail("zapformer sa_qkp_w output dim mismatch");
            }
            for (int r = H * qd; r < 2 * H * qd; ++r) {
                qkp_b_f[static_cast<size_t>(r)] *= inv_sq_qd;
                float * row = qkp_w_f.data() + static_cast<size_t>(r) * static_cast<size_t>(qkp_in_dim);
                for (int64_t c = 0; c < qkp_in_dim; ++c) row[c] *= inv_sq_qd;
            }
            Var qkp_w = b.const_blob(qkp_w_f, { qkp_out_dim, qkp_in_dim, 1, 1 });
            Var qkp_b = b.const_blob(qkp_b_f, { qkp_out_dim });
            Var qkp = b.conv2d(qkp_norm, qkp_w, &qkp_b, 1, 1, 0, 0, 0, 0, 1);

            auto qkp_parts = b.split_axis(qkp, 1, { H * qd, H * qd, H * pd });
            Var q = qkp_parts[0];
            Var k_new = qkp_parts[1];
            Var p = qkp_parts[2];

            Var k_full = b.concat({ ck_in, k_new }, 3);
            Var ck_out = b.slice_axis(k_full, 3, k_len - left_s, k_len);

            Var qh = b.transpose(b.reshape(q, { 1, H, qd, T_s }), { 0, 1, 3, 2 });
            Var kh = b.reshape(k_full, { 1, H, qd, k_len });
            Var scores = b.matmul(qh, kh);

            // Precompute rx = sa_rpos_w @ freq_basis^T -> [1, H, pd, seq_len2]
            const int two_f = 2 * cfg.num_freqs;
            const std::vector<float> rpos_w = read_ggml_f32(ly.sa_rpos_w); // [H*pd, 2F]
            std::vector<float> rx(static_cast<size_t>(H * pd) * static_cast<size_t>(seq_len2), 0.0f);
            for (int r = 0; r < H * pd; ++r) {
                const float * wr = rpos_w.data() + static_cast<size_t>(r) * static_cast<size_t>(two_f);
                float * dst = rx.data() + static_cast<size_t>(r) * static_cast<size_t>(seq_len2);
                for (int j = 0; j < seq_len2; ++j) {
                    const float * fr = freq_basis.data() + static_cast<size_t>(j) * static_cast<size_t>(two_f);
                    float acc = 0.0f;
                    for (int k = 0; k < two_f; ++k) acc += wr[k] * fr[k];
                    dst[j] = acc;
                }
            }
            Var rx_c = b.const_blob(rx, { 1, H, pd, seq_len2 });
            Var ph = b.transpose(b.reshape(p, { 1, H, pd, T_s }), { 0, 1, 3, 2 });
            Var pscores = b.rel_pos_shift(b.matmul(ph, rx_c), T_s, left_s);
            Var aw = b.softmax(b.add(b.add(scores, pscores), attn_mask), 3);

            // Value + gating + CausalWeightedMean
            Var vg = b.linear_1x1(src, ly.sa_vg_w, ly.sa_vg_b);
            auto vg_parts = b.split_axis(vg, 1, { H * vd, H * vd, H * vd });
            Var v = b.mul(vg_parts[0], b.sigmoid(vg_parts[1]));
            Var g_out = vg_parts[2];

            Var cawm_chunk_out;
            Var wm = zap_causal_weighted_mean(b, v, utri, ramp, ly.sa_wm, cawm_in, wm_beta, cawm_chunk_out);

            Var v_full = b.concat({ cv_in, v }, 3);
            Var cv_out = b.slice_axis(v_full, 3, k_len - left_s, k_len);
            Var av = b.reshape(b.matmul(b.reshape(v_full, { 1, H, vd, k_len }), aw, false, true),
                               { 1, H * vd, 1, T_s });
            av = b.mul(b.add(av, wm), b.sigmoid(g_out));
            src = b.add(src, b.linear_1x1(av, ly.sa_out_w, ly.sa_out_b));

            kv_layers_out.push_back(b.concat({ ck_out, cv_out }, 1));

            if (has_conv) {
                // Conv in_proj(3.0 * src) -> fold 3.0 into weight
                Var cproj = b.linear_1x1(src, ly.conv_in_w, ly.conv_in_b, 3.0f, 1.0f);
                auto cparts = b.split_axis(cproj, 1, { d, d });
                Var xc = b.mul(cparts[0], valid_mask);
                Var yg = b.sigmoid(cparts[1]);

                Var ccwm_chunk_out;
                Var cwm = zap_causal_weighted_mean(b, xc, utri, ramp, ly.conv_wm, ccwm_in, wm_beta, ccwm_chunk_out);
                wm_layers_out.push_back(b.concat({ cawm_chunk_out, ccwm_chunk_out }, 1));

                Var c_cat = b.concat({ conv_layers_in[static_cast<size_t>(l)], xc }, 3);
                const int64_t ctot = conv_pad + T_s;
                Var cc_out = b.slice_axis(c_cat, 3, ctot - conv_pad, ctot);
                conv_layers_out.push_back(cc_out);

                const std::vector<float> dw_w_f = read_ggml_f32(ly.conv_dw_w);
                Var dw_y = dw_conv1d_ane(b, c_cat, dw_w_f, nullptr, d, kernel, 0, 0);
                Var cout = b.silu(b.mul(b.add(dw_y, cwm), yg));
                src = b.add(src, b.linear_1x1(cout, ly.conv_out_w, ly.conv_out_b));

                // FFN 2
                src = b.add(src, zap_ffn(b, src, ly.ff2_in_w, ly.ff2_in_b, ly.ff2_out_w, ly.ff2_out_b));
            } else {
                wm_layers_out.push_back(cawm_chunk_out);
            }

            // Residual mix: src_orig + 0.25 * (src - src_orig)
            src = b.add(src_orig, b.scale(b.sub(src, src_orig), 0.25f));

            // Drift-free & overflow-safe CausalSequenceNorm:
            //   xs = src * 0.25  (safe up to |src| = 1023 without FP16 overflow)
            //   m_s = mean(xs^2) = mean(src^2) / 16
            //   run_msq_s = prev_msq_s + beta * (cumsum(m_s) - ramp * prev_msq_s)
            //   chunk_msq_s = cumsum(m_s)[T_s - 1] / T_s  (returned to host FP64 master)
            //   scales = rsqrt(relu(run_msq_s), 6.2e-5) * (norm_scale * 0.25) + norm_offset
            Var xs = b.scale(src, 0.25f);
            Var sq = b.mul(xs, xs);
            Var m = b.reduce_mean_axis1(sq); // [1, 1, 1, T_s]
            Var cs = b.matmul(m, utri);      // [1, 1, 1, T_s]
            Var prev_msq = nmsq_layers[static_cast<size_t>(l)];
            Var run_msq = b.add(prev_msq, b.mul(b.sub(cs, b.mul(prev_msq, ramp)), nb_layers[static_cast<size_t>(l)]));
            nmsq_layers_out.push_back(b.scale(b.slice_axis(cs, 3, T_s - 1, T_s), 1.0f / static_cast<float>(T_s)));
            Var scales = b.add_scalar(b.scale(b.rsqrt_op(b.relu(run_msq), 6.2e-5f), ly.norm_scale * 0.25f), ly.norm_offset);
            src = b.clip(b.mul(src, scales), -5.0f, 5.0f);

            src_with_bypass = b.add(src_with_bypass, b.scale(src, st.residual_scales[static_cast<size_t>(l + 1)]));
        }

        b.add_output(sp + "kv_cache_out", b.concat(kv_layers_out, 1));
        b.add_output(sp + "wm_chunk_mean_out", b.concat(wm_layers_out, 1));
        b.add_output(sp + "norm_chunk_msq_out", b.concat(nmsq_layers_out, 1));
        if (has_conv) {
            b.add_output(sp + "conv_cache_out", b.concat(conv_layers_out, 1));
        }

        // Pre-transpose proj_w [d, full_dim] -> [full_dim, d, 1, 1]
        std::vector<float> proj_t_f(static_cast<size_t>(full_dim) * static_cast<size_t>(d));
        for (int64_t r = 0; r < d; ++r) {
            for (int64_t c = 0; c < full_dim; ++c) {
                proj_t_f[static_cast<size_t>(c) * static_cast<size_t>(d) + static_cast<size_t>(r)] =
                    proj_f[static_cast<size_t>(r) * static_cast<size_t>(full_dim) + static_cast<size_t>(c)];
            }
        }
        Var proj_t_w = b.const_blob(proj_t_f, { full_dim, d, 1, 1 });
        x = b.add(x_orig_fulldim, b.conv2d(src_with_bypass, proj_t_w, nullptr, 1, 1, 0, 0, 0, 0, 1));
        x = zap_upsample_by(b, x, ds);
    }

    const int od = cfg.output_downsampling_factor;
    x = zap_downsample_by(b, x, od);
    Var enc_out = b.zap_rms_norm(x, model.zap_out_norm_scale(), model.zap_out_norm_eps());
    b.add_output("encoder_out", enc_out);

    CoremlPackageInfo info;
    info.arch = Arch::Zapformer;
    info.chunk_fbank_frames = chunk_fbank;
    info.chunk_50hz_frames = T_50;
    info.out_frames = static_cast<int>(enc_out.shape[3]);
    info.encoder_out_dim = static_cast<int>(enc_out.shape[1]);
    info.n_mels = cfg.n_mels;
    info.n_stacks = cfg.n_stacks;
    info.d0 = d0;
    info.cn_pad_h = 6;
    return info;
}

// Portable zero-dependency FIPS 180-4 SHA-256 for full-file content keying.
class Sha256 {
public:
    Sha256() {
        h_[0] = 0x6a09e667u; h_[1] = 0xbb67ae85u; h_[2] = 0x3c6ef372u; h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu; h_[5] = 0x9b05688cu; h_[6] = 0x1f83d9abu; h_[7] = 0x5be0cd19u;
    }

    void update(const void * data, size_t len) {
        const auto * p = static_cast<const uint8_t *>(data);
        total_ += len;
        if (buf_len_ > 0) {
            const size_t take = std::min(64 - buf_len_, len);
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            len -= take;
            if (buf_len_ == 64) {
                block(buf_);
                buf_len_ = 0;
            }
        }
        while (len >= 64) {
            block(p);
            p += 64;
            len -= 64;
        }
        if (len > 0) {
            std::memcpy(buf_, p, len);
            buf_len_ = len;
        }
    }

    void update_i64(int64_t v) {
        uint8_t b[8];
        const uint64_t u = static_cast<uint64_t>(v);
        for (int i = 0; i < 8; ++i) b[i] = static_cast<uint8_t>(u >> (8 * i));
        update(b, sizeof(b));
    }

    void update_str(const std::string & s) {
        update_i64(static_cast<int64_t>(s.size()));
        if (!s.empty()) update(s.data(), s.size());
    }

    std::array<uint8_t, 32> finish() {
        const uint64_t bits = total_ * 8ull;
        uint8_t pad = 0x80u;
        update(&pad, 1);
        static const uint8_t kZeros[64] = {};
        if (buf_len_ > 56) {
            update(kZeros, 64 - buf_len_);
        }
        update(kZeros, 56 - buf_len_);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) len_be[i] = static_cast<uint8_t>(bits >> (56 - 8 * i));
        update(len_be, 8);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[static_cast<size_t>(4 * i + 0)] = static_cast<uint8_t>(h_[i] >> 24);
            out[static_cast<size_t>(4 * i + 1)] = static_cast<uint8_t>(h_[i] >> 16);
            out[static_cast<size_t>(4 * i + 2)] = static_cast<uint8_t>(h_[i] >> 8);
            out[static_cast<size_t>(4 * i + 3)] = static_cast<uint8_t>(h_[i]);
        }
        return out;
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    void block(const uint8_t * p) {
        static constexpr uint32_t kK[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(p[4 * i]) << 24) |
                   (static_cast<uint32_t>(p[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(p[4 * i + 2]) << 8) |
                   static_cast<uint32_t>(p[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }

    uint32_t h_[8]{};
    uint8_t buf_[64]{};
    size_t buf_len_ = 0;
    uint64_t total_ = 0;
};

std::array<uint8_t, 32> file_content_sha256(const std::string & model_path) {
    std::string memo_key;
    uint64_t fsize = 0;
#if !defined(_WIN32)
    struct stat st{};
    if (::stat(model_path.c_str(), &st) == 0) {
        fsize = static_cast<uint64_t>(st.st_size);
        if (fsize >= 1024ull * 1024ull) {
#if defined(__APPLE__)
            const int64_t mtime_ns = static_cast<int64_t>(st.st_mtimespec.tv_sec) * 1000000000LL + st.st_mtimespec.tv_nsec;
#else
            const int64_t mtime_ns = static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000LL + st.st_mtim.tv_nsec;
#endif
            memo_key = model_path + "|" + std::to_string(st.st_dev) + "|" + std::to_string(st.st_ino) +
                       "|" + std::to_string(fsize) + "|" + std::to_string(mtime_ns);
        }
    }
#endif
    static std::mutex memo_mu;
    static std::unordered_map<std::string, std::array<uint8_t, 32>> memo;
    if (!memo_key.empty()) {
        std::lock_guard<std::mutex> lk(memo_mu);
        auto it = memo.find(memo_key);
        if (it != memo.end()) return it->second;
    }

    std::ifstream fh(model_path, std::ios::binary);
    if (!fh) {
        fail("cannot open GGUF file for content digest: " + model_path);
    }
    Sha256 sha;
    std::vector<char> buf(256u * 1024u);
    while (fh) {
        fh.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        const std::streamsize n = fh.gcount();
        if (n > 0) sha.update(buf.data(), static_cast<size_t>(n));
    }
    if (!fh.eof() && fh.fail()) {
        fail("read error while hashing GGUF file: " + model_path);
    }
    auto digest = sha.finish();
    if (!memo_key.empty()) {
        std::lock_guard<std::mutex> lk(memo_mu);
        if (memo.size() > 64) memo.clear();
        memo[memo_key] = digest;
    }
    return digest;
}

} // namespace

CoremlPackageInfo generate_tinyasr_coreml_mlpackage(const TinyAsrModel & model,
                                                    const std::string & package_dir,
                                                    CoremlCancelFn cancel_fn,
                                                    void * cancel_ctx) {
    if (model.metadata_only()) {
        fail("cannot generate Core ML package from metadata-only TinyAsrModel");
    }
    check_cancelled(cancel_fn, cancel_ctx);
    namespace fs = std::filesystem;
    const fs::path root(package_dir);
    const fs::path data_dir = root / "Data" / "com.apple.CoreML";
    const fs::path weights_dir = data_dir / "weights";

    std::error_code ec;
    fs::create_directories(weights_dir, ec);
    if (ec) fail("cannot create mlpackage directories at " + package_dir + ": " + ec.message());

    // Manifest.json
    static constexpr const char * kManifest =
        "{\n"
        "    \"fileFormatVersion\": \"1.0.0\",\n"
        "    \"itemInfoEntries\": {\n"
        "        \"08035C9F-F3EC-44C8-9A5C-6771296A172A\": {\n"
        "            \"author\": \"com.apple.CoreML\",\n"
        "            \"description\": \"CoreML Model Weights\",\n"
        "            \"name\": \"weights\",\n"
        "            \"path\": \"com.apple.CoreML/weights\"\n"
        "        },\n"
        "        \"E8BC2A87-45B7-466F-B0F9-E5A465C5332A\": {\n"
        "            \"author\": \"com.apple.CoreML\",\n"
        "            \"description\": \"CoreML Model Specification\",\n"
        "            \"name\": \"model.mlmodel\",\n"
        "            \"path\": \"com.apple.CoreML/model.mlmodel\"\n"
        "        }\n"
        "    },\n"
        "    \"rootModelIdentifier\": \"E8BC2A87-45B7-466F-B0F9-E5A465C5332A\"\n"
        "}\n";
    {
        std::ofstream mf(root / "Manifest.json", std::ios::binary | std::ios::trunc);
        if (!mf) fail("cannot write Manifest.json");
        mf << kManifest;
        if (!mf) fail("write failed on Manifest.json");
    }

    BlobStore blobs;
    MilBuilder builder(blobs);
    CoremlPackageInfo info = (model.config().arch == Arch::Zipformer)
        ? build_zipformer_mil(model, builder, cancel_fn, cancel_ctx)
        : build_zapformer_mil(model, builder, cancel_fn, cancel_ctx);

    check_cancelled(cancel_fn, cancel_ctx);
    const std::string proto = builder.serialize_model();
    info.weight_bytes = blobs.write_file((weights_dir / "weight.bin").string());
    info.model_proto_bytes = proto.size();

    check_cancelled(cancel_fn, cancel_ctx);
    {
        std::ofstream mf(data_dir / "model.mlmodel", std::ios::binary | std::ios::trunc);
        if (!mf) fail("cannot write model.mlmodel");
        mf.write(proto.data(), static_cast<std::streamsize>(proto.size()));
        if (!mf) fail("write failed on model.mlmodel");
    }

    return info;
}

std::string tinyasr_coreml_cache_key(const TinyAsrModel & model,
                                     const std::string & model_path) {
    const auto & cfg = model.config();
    Sha256 sha;
    sha.update_str("tinyasr-coreml-mil");
    sha.update_i64(TINYASR_COREML_SCHEMA_VERSION);
    sha.update_i64(static_cast<int64_t>(cfg.arch));
    sha.update_i64(cfg.n_mels);
    sha.update_i64(cfg.n_stacks);
    sha.update_i64(cfg.chunk_frames);
    sha.update_i64(cfg.left_context_frames);
    sha.update_i64(cfg.output_downsampling_factor);
    sha.update_i64(cfg.encoder_out_dim);
    sha.update_i64(cfg.pos_dim);
    sha.update_i64(cfg.num_freqs);
    for (int v : cfg.num_encoder_layers)  sha.update_i64(v);
    for (int v : cfg.downsampling_factor) sha.update_i64(v);
    for (int v : cfg.encoder_dim)         sha.update_i64(v);
    for (int v : cfg.feedforward_dim)     sha.update_i64(v);
    for (int v : cfg.num_heads)           sha.update_i64(v);
    for (int v : cfg.query_head_dim)      sha.update_i64(v);
    for (int v : cfg.value_head_dim)      sha.update_i64(v);
    for (int v : cfg.pos_head_dim)        sha.update_i64(v);
    for (int v : cfg.cnn_module_kernel)   sha.update_i64(v);
    sha.update_str(cfg.name);

    const auto content = file_content_sha256(model_path);
    sha.update(content.data(), content.size());

    const auto final_digest = sha.finish();
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (uint8_t b : final_digest) {
        oss << std::setw(2) << static_cast<unsigned>(b);
    }
    return oss.str();
}

} // namespace parakeet::tinyasr::detail
