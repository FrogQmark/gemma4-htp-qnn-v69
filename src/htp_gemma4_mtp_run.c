#include <stdint.h>
#include <stddef.h>
#include <stdarg.h>
#include <stdbool.h>

typedef void FILE;

extern int printf(const char *fmt, ...);
extern int vprintf(const char *fmt, va_list ap);
extern int snprintf(char *str, size_t size, const char *fmt, ...);
extern int fflush(void *stream);
extern void *fopen(const char *path, const char *mode);
extern int fseek(void *stream, long offset, int whence);
extern long ftell(void *stream);
extern size_t fread(void *ptr, size_t size, size_t nmemb, void *stream);
extern size_t fwrite(const void *ptr, size_t size, size_t nmemb, void *stream);
extern int fclose(void *stream);
extern int open(const char *pathname, int flags, ...);
extern int close(int fd);
extern long pread(int fd, void *buf, size_t count, long offset);
extern void *malloc(size_t size);
extern void *calloc(size_t nmemb, size_t size);
extern void free(void *ptr);
extern void *memcpy(void *dst, const void *src, size_t n);
extern void *memset(void *s, int c, size_t n);
extern int strcmp(const char *a, const char *b);
extern int strncmp(const char *a, const char *b, size_t n);
extern char *strstr(const char *haystack, const char *needle);
extern int atoi(const char *s);
extern double atof(const char *s);
extern void *dlopen(const char *filename, int flags);
extern void *dlsym(void *handle, const char *symbol);
extern char *dlerror(void);
extern void *mmap(void *addr, size_t length, int prot, int flags, int fd, long offset);
extern int munmap(void *addr, size_t length);
extern int ioctl(int fd, unsigned long request, ...);
extern double cos(double x);
extern double sin(double x);
extern double pow(double x, double y);
extern float sqrtf(float x);
extern long lrintf(float x);
struct timespec { long tv_sec; long tv_nsec; };
extern int clock_gettime(int clk_id, struct timespec *tp);

#define O_RDONLY 0
#define CLOCK_MONOTONIC 1
#define SEEK_SET 0
#define SEEK_END 2
#define RTLD_NOW 2
#define RTLD_LOCAL 0
#define PROT_READ 1
#define PROT_WRITE 2
#define MAP_SHARED 1
#define MAP_FAILED ((void*)-1)
#define fprintf(s, ...) printf(__VA_ARGS__)
#define vfprintf(s, f, a) vprintf(f, a)
#define perror(s) printf("ERR: %s\n", s)
#define stdout ((void*)0)
#define stderr ((void*)0)

#define DMA_BUF_IOCTL_SYNC 0x40086200UL
#define DMA_BUF_SYNC_READ  (1ULL << 0)
#define DMA_BUF_SYNC_WRITE (2ULL << 0)
#define DMA_BUF_SYNC_START (0ULL << 2)
#define DMA_BUF_SYNC_END   (1ULL << 2)
struct dma_buf_sync { uint64_t flags; };

#include "QnnInterface.h"
#include "QnnTypes.h"
#include "QnnMem.h"
#include "System/QnnSystemInterface.h"
#include "HTP/QnnHtpDevice.h"
#include "HTP/QnnHtpMem.h"
#include "HTP/QnnHtpPerfInfrastructure.h"

#define NUM_LAYERS 35
#define S1A_LAYERS 8
#define S1B_LAYERS 7
#define S1_LAYERS 15
#define S2_LAYERS 10
#define S3_LAYERS 10
#define HIDDEN_SIZE 1536
#define PLE_DIM 256
#define HEAD_DIM_S 256
#define HEAD_DIM_F 512
#define HALF_ROT_S 128
#define HALF_ROT_F 64
#define MAX_PAST 640
#define AR_VERIFY 4
#define AR_PREFILL 32
#define ARGMAX_CHUNKS 16
#define ARGMAX_CHUNK_LEN 16384
#define VOCAB_SIZE (ARGMAX_CHUNKS * ARGMAX_CHUNK_LEN)
#define ALIGN4K(x) (((size_t)(x) + 4095ULL) & ~4095ULL)

static int g_use_raw = 0;

static inline int layer_hd(int l) {
    return (l % 5 == 4) ? HEAD_DIM_F : HEAD_DIM_S;
}

#pragma pack(push, 1)
typedef struct {
    float scale;
    int8_t q[HIDDEN_SIZE];
} EmbRec;

typedef struct {
    float scale;
    int8_t q[PLE_DIM];
} PleLayerRec;
#pragma pack(pop)

typedef struct {
    float pm_norm[PLE_DIM];
    float pm_proj_scale[NUM_LAYERS * PLE_DIM];
    int8_t pm_proj_q[NUM_LAYERS * PLE_DIM * HIDDEN_SIZE];
} PleCpuModel;

static void* read_file_alloc(const char* path, size_t* out_size) {
    FILE* f = fopen(path, "rb");
    if (!f) { perror(path); return NULL; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    void* buf = malloc((size_t)sz);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return NULL; }
    fclose(f);
    *out_size = (size_t)sz;
    return buf;
}

static size_t dtype_size(Qnn_DataType_t dt) {
    switch (dt) {
        case QNN_DATATYPE_INT_8:
        case QNN_DATATYPE_UINT_8:
        case QNN_DATATYPE_SFIXED_POINT_8:
        case QNN_DATATYPE_UFIXED_POINT_8:
        case QNN_DATATYPE_BOOL_8:
            return 1;
        case QNN_DATATYPE_INT_16:
        case QNN_DATATYPE_UINT_16:
        case QNN_DATATYPE_SFIXED_POINT_16:
        case QNN_DATATYPE_UFIXED_POINT_16:
        case QNN_DATATYPE_FLOAT_16:
            return 2;
        default:
            return 4;
    }
}

static inline uint16_t quant_u16(float val, float scale, int32_t offset) {
    int32_t q = (int32_t)lrintf(val / scale) - offset;
    if (q < 0) q = 0;
    if (q > 65535) q = 65535;
    return (uint16_t)q;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static void log_cb(const char* fmt, QnnLog_Level_t level, uint64_t timestamp, va_list args) {
    (void)timestamp;
    if (level <= QNN_LOG_LEVEL_ERROR) {
        fprintf(stderr, "[QNN] ");
        vfprintf(stderr, fmt, args);
        fprintf(stderr, "\n");
    }
}

typedef struct {
    size_t off_h0_ar1, off_h0_ar4, off_h0_ar32;
    size_t off_h1ab_ar1, off_h1ab_ar4, off_h1ab_ar32;
    size_t off_h12_ar1, off_h12_ar4, off_h12_ar32;
    size_t off_h23_ar1, off_h23_ar4, off_h23_ar32;
    size_t off_h34_ar1, off_h34_ar4, off_h34_ar32;
    size_t off_ple_s1a_ar1, off_ple_s1a_ar4, off_ple_s1a_ar32;
    size_t off_ple_s1b_ar1, off_ple_s1b_ar4, off_ple_s1b_ar32;
    size_t off_ple_s2_ar1, off_ple_s2_ar4, off_ple_s2_ar32;
    size_t off_ple_s3_ar1, off_ple_s3_ar4, off_ple_s3_ar32;
    size_t off_m_ar1, off_m_ar4, off_m_ar32;
    size_t off_coss_ar1, off_sins_ar1, off_cosf_ar1, off_sinf_ar1;
    size_t off_coss_ar4, off_sins_ar4, off_cosf_ar4, off_sinf_ar4;
    size_t off_coss_ar32, off_sins_ar32, off_cosf_ar32, off_sinf_ar32;
    size_t off_k_in[S1_LAYERS], off_v_in[S1_LAYERS];
    size_t off_k_out_ar1[S1_LAYERS], off_v_out_ar1[S1_LAYERS];
    size_t off_k_out_ar4[S1_LAYERS], off_v_out_ar4[S1_LAYERS];
    size_t off_k_out_ar32[S1_LAYERS], off_v_out_ar32[S1_LAYERS];
    size_t off_chunk_vals, off_chunk_idx;
    size_t off_mtp_emb, off_mtp_h, off_mtp_mask;
    size_t off_mtp_coss, off_mtp_sins, off_mtp_cosf, off_mtp_sinf;
    size_t off_mtp_k13, off_mtp_v13, off_mtp_k14, off_mtp_v14;
    size_t off_mtp_vals, off_mtp_idx, off_mtp_post;
    size_t total_size;
} DmaLayout;

static void init_layout(DmaLayout* L) {
    size_t cur = 0;
    #define ALLOC(field, bytes) do { L->field = cur; cur += ALIGN4K(bytes); } while (0)
    ALLOC(off_h0_ar1, 1 * HIDDEN_SIZE * 2);
    ALLOC(off_h0_ar4, AR_VERIFY * HIDDEN_SIZE * 2);
    ALLOC(off_h0_ar32, AR_PREFILL * HIDDEN_SIZE * 2);
    ALLOC(off_h1ab_ar1, 1 * HIDDEN_SIZE * 2);
    ALLOC(off_h1ab_ar4, AR_VERIFY * HIDDEN_SIZE * 2);
    ALLOC(off_h1ab_ar32, AR_PREFILL * HIDDEN_SIZE * 2);
    ALLOC(off_h12_ar1, 1 * HIDDEN_SIZE * 2);
    ALLOC(off_h12_ar4, AR_VERIFY * HIDDEN_SIZE * 2);
    ALLOC(off_h12_ar32, AR_PREFILL * HIDDEN_SIZE * 2);
    ALLOC(off_h23_ar1, 1 * HIDDEN_SIZE * 2);
    ALLOC(off_h23_ar4, AR_VERIFY * HIDDEN_SIZE * 2);
    ALLOC(off_h23_ar32, AR_PREFILL * HIDDEN_SIZE * 2);
    ALLOC(off_h34_ar1, 1 * HIDDEN_SIZE * 2);
    ALLOC(off_h34_ar4, AR_VERIFY * HIDDEN_SIZE * 2);
    ALLOC(off_h34_ar32, AR_PREFILL * HIDDEN_SIZE * 2);

    ALLOC(off_ple_s1a_ar1, 1 * S1A_LAYERS * PLE_DIM * 2);
    ALLOC(off_ple_s1a_ar4, AR_VERIFY * S1A_LAYERS * PLE_DIM * 2);
    ALLOC(off_ple_s1a_ar32, AR_PREFILL * S1A_LAYERS * PLE_DIM * 2);
    ALLOC(off_ple_s1b_ar1, 1 * S1B_LAYERS * PLE_DIM * 2);
    ALLOC(off_ple_s1b_ar4, AR_VERIFY * S1B_LAYERS * PLE_DIM * 2);
    ALLOC(off_ple_s1b_ar32, AR_PREFILL * S1B_LAYERS * PLE_DIM * 2);
    ALLOC(off_ple_s2_ar1, 1 * S2_LAYERS * PLE_DIM * 2);
    ALLOC(off_ple_s2_ar4, AR_VERIFY * S2_LAYERS * PLE_DIM * 2);
    ALLOC(off_ple_s2_ar32, AR_PREFILL * S2_LAYERS * PLE_DIM * 2);
    ALLOC(off_ple_s3_ar1, 1 * S3_LAYERS * PLE_DIM * 2);
    ALLOC(off_ple_s3_ar4, AR_VERIFY * S3_LAYERS * PLE_DIM * 2);
    ALLOC(off_ple_s3_ar32, AR_PREFILL * S3_LAYERS * PLE_DIM * 2);

    ALLOC(off_m_ar1, 1 * (MAX_PAST + 1) * 2);
    ALLOC(off_m_ar4, AR_VERIFY * (MAX_PAST + AR_VERIFY) * 2);
    ALLOC(off_m_ar32, AR_PREFILL * (MAX_PAST + AR_PREFILL) * 2);

    ALLOC(off_coss_ar1, 1 * HALF_ROT_S * 2);
    ALLOC(off_sins_ar1, 1 * HALF_ROT_S * 2);
    ALLOC(off_cosf_ar1, 1 * HALF_ROT_F * 2);
    ALLOC(off_sinf_ar1, 1 * HALF_ROT_F * 2);

    ALLOC(off_coss_ar4, AR_VERIFY * HALF_ROT_S * 2);
    ALLOC(off_sins_ar4, AR_VERIFY * HALF_ROT_S * 2);
    ALLOC(off_cosf_ar4, AR_VERIFY * HALF_ROT_F * 2);
    ALLOC(off_sinf_ar4, AR_VERIFY * HALF_ROT_F * 2);

    ALLOC(off_coss_ar32, AR_PREFILL * HALF_ROT_S * 2);
    ALLOC(off_sins_ar32, AR_PREFILL * HALF_ROT_S * 2);
    ALLOC(off_cosf_ar32, AR_PREFILL * HALF_ROT_F * 2);
    ALLOC(off_sinf_ar32, AR_PREFILL * HALF_ROT_F * 2);

    for (int l = 0; l < S1_LAYERS; l++) {
        size_t hd = (size_t)layer_hd(l);
        ALLOC(off_k_in[l], MAX_PAST * hd * 2);
        ALLOC(off_v_in[l], MAX_PAST * hd * 2);
        ALLOC(off_k_out_ar1[l], 1 * hd * 2);
        ALLOC(off_v_out_ar1[l], 1 * hd * 2);
        ALLOC(off_k_out_ar4[l], AR_VERIFY * hd * 2);
        ALLOC(off_v_out_ar4[l], AR_VERIFY * hd * 2);
        ALLOC(off_k_out_ar32[l], AR_PREFILL * hd * 2);
        ALLOC(off_v_out_ar32[l], AR_PREFILL * hd * 2);
    }
    ALLOC(off_chunk_vals, ARGMAX_CHUNKS * 4);
    ALLOC(off_chunk_idx, ARGMAX_CHUNKS * 4);
    ALLOC(off_mtp_emb, 1 * HIDDEN_SIZE * 2);
    ALLOC(off_mtp_h, 1 * HIDDEN_SIZE * 2);
    ALLOC(off_mtp_mask, 1 * MAX_PAST * 2);
    ALLOC(off_mtp_coss, 1 * HALF_ROT_S * 2);
    ALLOC(off_mtp_sins, 1 * HALF_ROT_S * 2);
    ALLOC(off_mtp_cosf, 1 * HALF_ROT_F * 2);
    ALLOC(off_mtp_sinf, 1 * HALF_ROT_F * 2);
    ALLOC(off_mtp_k13, MAX_PAST * HEAD_DIM_S * 2);
    ALLOC(off_mtp_v13, MAX_PAST * HEAD_DIM_S * 2);
    ALLOC(off_mtp_k14, MAX_PAST * HEAD_DIM_F * 2);
    ALLOC(off_mtp_v14, MAX_PAST * HEAD_DIM_F * 2);
    ALLOC(off_mtp_vals, ARGMAX_CHUNKS * 2 * 4);
    ALLOC(off_mtp_idx, ARGMAX_CHUNKS * 2 * 4);
    ALLOC(off_mtp_post, 1 * HIDDEN_SIZE * 2);
    #undef ALLOC
    L->total_size = cur;
}

typedef struct {
    Qnn_GraphHandle_t gh;
    uint32_t n_in, n_out;
    Qnn_Tensor_t* in_t;
    Qnn_Tensor_t* out_t;
} GraphExec;

typedef struct {
    Qnn_ContextHandle_t ctx_h;
    GraphExec g_ar1;
    GraphExec g_ar4;
    GraphExec g_ar32;
    float h_in_sc, h_out_sc, ple_sc, cos_s_sc, sin_s_sc, cos_f_sc, sin_f_sc;
    int32_t h_in_off, h_out_off, ple_off, cos_s_off, sin_s_off, cos_f_off, sin_f_off;
    float emb_sc, k13_sc, v13_sc, k14_sc, v14_sc, post_sc;
    int32_t emb_off, k13_off, v13_off, k14_off, v14_off, post_off;
    Qnn_DataType_t vals_dtype, idx_dtype;
    float vals_sc;
    int32_t vals_off;
    Qnn_MemHandle_t kv_in_mh[S1_LAYERS * 2];
} ShardBundle;

// shard_id: 1=1A, 2=1B, 3=2, 4=3, 5=4
static int reg_tensor_dmabuf(
    QNN_INTERFACE_VER_TYPE api, Qnn_ContextHandle_t ctx_h, int fd, uint8_t* dma_ptr,
    size_t total_sz, size_t offset, Qnn_Tensor_t* t, Qnn_MemHandle_t* out_mh
) {
    if (g_use_raw) {
        size_t nelem = 1;
        for (uint32_t d = 0; d < t->v1.rank; d++) nelem *= t->v1.dimensions[d];
        t->v1.memType = QNN_TENSORMEMTYPE_RAW;
        t->v1.clientBuf.data = dma_ptr + offset;
        t->v1.clientBuf.dataSize = (uint32_t)(nelem * dtype_size(t->v1.dataType));
        return 0;
    }
    QnnMemHtp_Descriptor_t hd = { QNN_HTP_MEM_SHARED_BUFFER, (uint64_t)total_sz, { .sharedBufferConfig = { fd, (uint64_t)offset } } };
    Qnn_MemDescriptor_t md = { { t->v1.rank, t->v1.dimensions, NULL }, t->v1.dataType, QNN_MEM_TYPE_CUSTOM, { .customInfo = &hd } };
    Qnn_MemHandle_t mh = NULL;
    Qnn_ErrorHandle_t err = api.memRegister(ctx_h, &md, 1, &mh);
    if (err != QNN_SUCCESS) {
        fprintf(stderr, "memRegister failed for %s (off=%zu): err=%llu\n", t->v1.name, offset, (unsigned long long)err);
        return 1;
    }
    t->v1.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
    t->v1.memHandle = mh;
    if (out_mh) *out_mh = mh;
    return 0;
}

static size_t map_tensor_offset(const DmaLayout* L, int shard_id, int ar_mode, const char* name) {
    if (shard_id == 6) {
        if (strcmp(name, "emb_in") == 0) return L->off_mtp_emb;
        if (strcmp(name, "h_in") == 0) return L->off_mtp_h;
        if (strcmp(name, "mask") == 0) return L->off_mtp_mask;
        if (strcmp(name, "cos_s") == 0) return L->off_mtp_coss;
        if (strcmp(name, "sin_s") == 0) return L->off_mtp_sins;
        if (strcmp(name, "cos_f") == 0) return L->off_mtp_cosf;
        if (strcmp(name, "sin_f") == 0) return L->off_mtp_sinf;
        if (strcmp(name, "k13") == 0) return L->off_mtp_k13;
        if (strcmp(name, "v13") == 0) return L->off_mtp_v13;
        if (strcmp(name, "k14") == 0) return L->off_mtp_k14;
        if (strcmp(name, "v14") == 0) return L->off_mtp_v14;
        if (strcmp(name, "chunk_vals") == 0) return L->off_mtp_vals;
        if (strcmp(name, "chunk_idx") == 0) return L->off_mtp_idx;
        if (strcmp(name, "post_proj") == 0) return L->off_mtp_post;
        return (size_t)-1;
    }
    #define SEL_AR(a1, a4, a32) ((ar_mode == 32) ? (a32) : ((ar_mode == 4) ? (a4) : (a1)))
    if (strcmp(name, "hidden_in") == 0) {
        if (shard_id == 1) return SEL_AR(L->off_h0_ar1, L->off_h0_ar4, L->off_h0_ar32);
        if (shard_id == 2) return SEL_AR(L->off_h1ab_ar1, L->off_h1ab_ar4, L->off_h1ab_ar32);
        if (shard_id == 3) return SEL_AR(L->off_h12_ar1, L->off_h12_ar4, L->off_h12_ar32);
        if (shard_id == 4) return SEL_AR(L->off_h23_ar1, L->off_h23_ar4, L->off_h23_ar32);
        return L->off_h34_ar1;
    }
    if (strcmp(name, "hidden_out") == 0) {
        if (shard_id == 1) return SEL_AR(L->off_h1ab_ar1, L->off_h1ab_ar4, L->off_h1ab_ar32);
        if (shard_id == 2) return SEL_AR(L->off_h12_ar1, L->off_h12_ar4, L->off_h12_ar32);
        if (shard_id == 3) return SEL_AR(L->off_h23_ar1, L->off_h23_ar4, L->off_h23_ar32);
        return SEL_AR(L->off_h34_ar1, L->off_h34_ar4, L->off_h34_ar32);
    }
    if (strcmp(name, "ple_in") == 0) {
        if (shard_id == 1) return SEL_AR(L->off_ple_s1a_ar1, L->off_ple_s1a_ar4, L->off_ple_s1a_ar32);
        if (shard_id == 2) return SEL_AR(L->off_ple_s1b_ar1, L->off_ple_s1b_ar4, L->off_ple_s1b_ar32);
        if (shard_id == 3) return SEL_AR(L->off_ple_s2_ar1, L->off_ple_s2_ar4, L->off_ple_s2_ar32);
        return SEL_AR(L->off_ple_s3_ar1, L->off_ple_s3_ar4, L->off_ple_s3_ar32);
    }
    if (strcmp(name, "chunk_vals") == 0) return L->off_chunk_vals;
    if (strcmp(name, "chunk_idx") == 0) return L->off_chunk_idx;
    if (strcmp(name, "mask") == 0) return SEL_AR(L->off_m_ar1, L->off_m_ar4, L->off_m_ar32);
    if (strcmp(name, "cos_s") == 0) return SEL_AR(L->off_coss_ar1, L->off_coss_ar4, L->off_coss_ar32);
    if (strcmp(name, "sin_s") == 0) return SEL_AR(L->off_sins_ar1, L->off_sins_ar4, L->off_sins_ar32);
    if (strcmp(name, "cos_f") == 0) return SEL_AR(L->off_cosf_ar1, L->off_cosf_ar4, L->off_cosf_ar32);
    if (strcmp(name, "sin_f") == 0) return SEL_AR(L->off_sinf_ar1, L->off_sinf_ar4, L->off_sinf_ar32);

    if (strncmp(name, "pk_", 3) == 0) return L->off_k_in[atoi(name + 3)];
    if (strncmp(name, "pv_", 3) == 0) return L->off_v_in[atoi(name + 3)];
    if (strncmp(name, "ko_", 3) == 0) { int l = atoi(name + 3); return SEL_AR(L->off_k_out_ar1[l], L->off_k_out_ar4[l], L->off_k_out_ar32[l]); }
    if (strncmp(name, "vo_", 3) == 0) { int l = atoi(name + 3); return SEL_AR(L->off_v_out_ar1[l], L->off_v_out_ar4[l], L->off_v_out_ar32[l]); }

    if (strcmp(name, "pk13") == 0) return L->off_k_in[13];
    if (strcmp(name, "pv13") == 0) return L->off_v_in[13];
    if (strcmp(name, "pk14") == 0) return L->off_k_in[14];
    if (strcmp(name, "pv14") == 0) return L->off_v_in[14];
    if (strcmp(name, "ck13") == 0) return SEL_AR(L->off_k_out_ar1[13], L->off_k_out_ar4[13], L->off_k_out_ar32[13]);
    if (strcmp(name, "cv13") == 0) return SEL_AR(L->off_v_out_ar1[13], L->off_v_out_ar4[13], L->off_v_out_ar32[13]);
    if (strcmp(name, "ck14") == 0) return SEL_AR(L->off_k_out_ar1[14], L->off_k_out_ar4[14], L->off_k_out_ar32[14]);
    if (strcmp(name, "cv14") == 0) return SEL_AR(L->off_v_out_ar1[14], L->off_v_out_ar4[14], L->off_v_out_ar32[14]);
    #undef SEL_AR
    return (size_t)-1;
}

static void extract_gi(QnnSystemContext_GraphInfo_t* gi, const char** name, uint32_t* nin, Qnn_Tensor_t** tin, uint32_t* nout, Qnn_Tensor_t** tout) {
    if (gi->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1) {
        *name = gi->graphInfoV1.graphName; *nin = gi->graphInfoV1.numGraphInputs; *tin = gi->graphInfoV1.graphInputs;
        *nout = gi->graphInfoV1.numGraphOutputs; *tout = gi->graphInfoV1.graphOutputs;
    } else if (gi->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2) {
        *name = gi->graphInfoV2.graphName; *nin = gi->graphInfoV2.numGraphInputs; *tin = gi->graphInfoV2.graphInputs;
        *nout = gi->graphInfoV2.numGraphOutputs; *tout = gi->graphInfoV2.graphOutputs;
    } else {
        *name = gi->graphInfoV3.graphName; *nin = gi->graphInfoV3.numGraphInputs; *tin = gi->graphInfoV3.graphInputs;
        *nout = gi->graphInfoV3.numGraphOutputs; *tout = gi->graphInfoV3.graphOutputs;
    }
}

static int bind_graph_dmabuf(
    QNN_INTERFACE_VER_TYPE api, ShardBundle* sb, GraphExec* ge, QnnSystemContext_GraphInfo_t* gi,
    int shard_id, int ar_mode, int dma_fd, uint8_t* dma_ptr, const DmaLayout* L, int init_kv
) {
    const char* gname = NULL; Qnn_Tensor_t *gin = NULL, *gout = NULL;
    extract_gi(gi, &gname, &ge->n_in, &gin, &ge->n_out, &gout);
    if (api.graphRetrieve(sb->ctx_h, gname, &ge->gh) != QNN_SUCCESS) {
        fprintf(stderr, "graphRetrieve failed for %s\n", gname); return 1;
    }
    ge->in_t = (Qnn_Tensor_t*)calloc(ge->n_in, sizeof(Qnn_Tensor_t));
    ge->out_t = (Qnn_Tensor_t*)calloc(ge->n_out, sizeof(Qnn_Tensor_t));

    for (uint32_t i = 0; i < ge->n_in; i++) {
        ge->in_t[i] = gin[i];
        Qnn_TensorV1_t* tv = &ge->in_t[i].v1;
        size_t off = map_tensor_offset(L, shard_id, ar_mode, tv->name);
        if (off == (size_t)-1) { fprintf(stderr, "Unmapped in tensor: %s\n", tv->name); return 1; }

        if (strcmp(tv->name, "hidden_in") == 0 && (ar_mode == 1 || sb->h_in_sc == 0.0f)) {
            sb->h_in_sc = tv->quantizeParams.scaleOffsetEncoding.scale;
            sb->h_in_off = tv->quantizeParams.scaleOffsetEncoding.offset;
        } else if (strcmp(tv->name, "h_in") == 0) {
            sb->h_in_sc = tv->quantizeParams.scaleOffsetEncoding.scale;
            sb->h_in_off = tv->quantizeParams.scaleOffsetEncoding.offset;
        } else if (strcmp(tv->name, "emb_in") == 0) {
            sb->emb_sc = tv->quantizeParams.scaleOffsetEncoding.scale;
            sb->emb_off = tv->quantizeParams.scaleOffsetEncoding.offset;
        } else if (strcmp(tv->name, "k13") == 0 || strcmp(tv->name, "pk13") == 0) {
            sb->k13_sc = tv->quantizeParams.scaleOffsetEncoding.scale;
            sb->k13_off = tv->quantizeParams.scaleOffsetEncoding.offset;
        } else if (strcmp(tv->name, "v13") == 0 || strcmp(tv->name, "pv13") == 0) {
            sb->v13_sc = tv->quantizeParams.scaleOffsetEncoding.scale;
            sb->v13_off = tv->quantizeParams.scaleOffsetEncoding.offset;
        } else if (strcmp(tv->name, "k14") == 0 || strcmp(tv->name, "pk14") == 0) {
            sb->k14_sc = tv->quantizeParams.scaleOffsetEncoding.scale;
            sb->k14_off = tv->quantizeParams.scaleOffsetEncoding.offset;
        } else if (strcmp(tv->name, "v14") == 0 || strcmp(tv->name, "pv14") == 0) {
            sb->v14_sc = tv->quantizeParams.scaleOffsetEncoding.scale;
            sb->v14_off = tv->quantizeParams.scaleOffsetEncoding.offset;
        } else if (strcmp(tv->name, "ple_in") == 0 && (ar_mode == 1 || sb->ple_sc == 0.0f)) {
            sb->ple_sc = tv->quantizeParams.scaleOffsetEncoding.scale;
            sb->ple_off = tv->quantizeParams.scaleOffsetEncoding.offset;
        } else if (strcmp(tv->name, "cos_s") == 0 && (ar_mode == 1 || sb->cos_s_sc == 0.0f)) {
            sb->cos_s_sc = tv->quantizeParams.scaleOffsetEncoding.scale;
            sb->cos_s_off = tv->quantizeParams.scaleOffsetEncoding.offset;
        } else if (strcmp(tv->name, "sin_s") == 0 && (ar_mode == 1 || sb->sin_s_sc == 0.0f)) {
            sb->sin_s_sc = tv->quantizeParams.scaleOffsetEncoding.scale;
            sb->sin_s_off = tv->quantizeParams.scaleOffsetEncoding.offset;
        } else if (strcmp(tv->name, "cos_f") == 0 && (ar_mode == 1 || sb->cos_f_sc == 0.0f)) {
            sb->cos_f_sc = tv->quantizeParams.scaleOffsetEncoding.scale;
            sb->cos_f_off = tv->quantizeParams.scaleOffsetEncoding.offset;
        } else if (strcmp(tv->name, "sin_f") == 0 && (ar_mode == 1 || sb->sin_f_sc == 0.0f)) {
            sb->sin_f_sc = tv->quantizeParams.scaleOffsetEncoding.scale;
            sb->sin_f_off = tv->quantizeParams.scaleOffsetEncoding.offset;
        }

        int kv_idx = -1;
        if (strncmp(tv->name, "pk_", 3) == 0) kv_idx = atoi(tv->name + 3) * 2;
        else if (strncmp(tv->name, "pv_", 3) == 0) kv_idx = atoi(tv->name + 3) * 2 + 1;
        else if (strcmp(tv->name, "pk13") == 0) kv_idx = 13 * 2;
        else if (strcmp(tv->name, "pv13") == 0) kv_idx = 13 * 2 + 1;
        else if (strcmp(tv->name, "pk14") == 0) kv_idx = 14 * 2;
        else if (strcmp(tv->name, "pv14") == 0) kv_idx = 14 * 2 + 1;

        if (kv_idx >= 0) {
            if ((shard_id == 1 || shard_id == 2) && init_kv) {
                int l = kv_idx / 2;
                size_t hd = (size_t)layer_hd(l);
                int32_t z = -tv->quantizeParams.scaleOffsetEncoding.offset;
                if (z < 0) z = 0; if (z > 65535) z = 65535;
                uint16_t* p = (uint16_t*)(dma_ptr + off);
                for (size_t j = 0; j < MAX_PAST * hd; j++) p[j] = (uint16_t)z;
            }
            if (sb->kv_in_mh[kv_idx] != NULL && !g_use_raw) {
                tv->memType = QNN_TENSORMEMTYPE_MEMHANDLE;
                tv->memHandle = sb->kv_in_mh[kv_idx];
                continue;
            }
            if (reg_tensor_dmabuf(api, sb->ctx_h, dma_fd, dma_ptr, L->total_size, off, &ge->in_t[i], &sb->kv_in_mh[kv_idx])) return 1;
        } else {
            if (reg_tensor_dmabuf(api, sb->ctx_h, dma_fd, dma_ptr, L->total_size, off, &ge->in_t[i], NULL)) return 1;
        }
    }

    for (uint32_t i = 0; i < ge->n_out; i++) {
        ge->out_t[i] = gout[i];
        Qnn_TensorV1_t* tv = &ge->out_t[i].v1;
        if (strcmp(tv->name, "chunk_vals") == 0) {
            sb->vals_dtype = tv->dataType;
            sb->vals_sc = tv->quantizeParams.scaleOffsetEncoding.scale;
            sb->vals_off = tv->quantizeParams.scaleOffsetEncoding.offset;
        } else if (strcmp(tv->name, "chunk_idx") == 0) {
            sb->idx_dtype = tv->dataType;
        } else if (strcmp(tv->name, "hidden_out") == 0) {
            sb->h_out_sc = tv->quantizeParams.scaleOffsetEncoding.scale;
            sb->h_out_off = tv->quantizeParams.scaleOffsetEncoding.offset;
        } else if (strcmp(tv->name, "post_proj") == 0) {
            sb->post_sc = tv->quantizeParams.scaleOffsetEncoding.scale;
            sb->post_off = tv->quantizeParams.scaleOffsetEncoding.offset;
        }
        size_t off = map_tensor_offset(L, shard_id, ar_mode, tv->name);
        if (off == (size_t)-1) { fprintf(stderr, "Unmapped out tensor: %s\n", tv->name); return 1; }
        if (reg_tensor_dmabuf(api, sb->ctx_h, dma_fd, dma_ptr, L->total_size, off, &ge->out_t[i], NULL)) return 1;
    }
    fprintf(stderr, "Bound graph '%s' (%u in, %u out) -> DMA-BUF\n", gname, ge->n_in, ge->n_out);
    return 0;
}

static int load_bundle(
    const char* bin_path, int shard_id, const QnnSystemInterface_t* sys, QnnSystemContext_Handle_t sys_ctx,
    QNN_INTERFACE_VER_TYPE api, Qnn_BackendHandle_t be_h, Qnn_DeviceHandle_t dev_h,
    int dma_fd, uint8_t* dma_ptr, const DmaLayout* L, ShardBundle* sb
) {
    size_t bsz = 0;
    void* bbuf = read_file_alloc(bin_path, &bsz);
    if (!bbuf) return 1;

    const QnnSystemContext_BinaryInfo_t* bi = NULL; Qnn_ContextBinarySize_t bisz = 0;
    if (sys->QNN_SYSTEM_INTERFACE_VER_NAME.systemContextGetBinaryInfo(sys_ctx, bbuf, bsz, &bi, &bisz) != QNN_SUCCESS) {
        fprintf(stderr, "systemContextGetBinaryInfo failed: %s\n", bin_path); return 1;
    }
    uint32_t ng = 0; QnnSystemContext_GraphInfo_t* gs = NULL;
    if (bi->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1) {
        ng = bi->contextBinaryInfoV1.numGraphs; gs = bi->contextBinaryInfoV1.graphs;
    } else if (bi->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) {
        ng = bi->contextBinaryInfoV2.numGraphs; gs = bi->contextBinaryInfoV2.graphs;
    } else {
        ng = bi->contextBinaryInfoV3.numGraphs; gs = bi->contextBinaryInfoV3.graphs;
    }
    if (api.contextCreateFromBinary(be_h, dev_h, NULL, bbuf, bsz, &sb->ctx_h, NULL) != QNN_SUCCESS) {
        fprintf(stderr, "contextCreateFromBinary failed: %s\n", bin_path); return 1;
    }
    free(bbuf);

    int did_kv_init = 0;
    for (uint32_t g = 0; g < ng; g++) {
        const char* gn = NULL; uint32_t ni = 0, no = 0; Qnn_Tensor_t *ti = NULL, *to = NULL;
        extract_gi(&gs[g], &gn, &ni, &ti, &no, &to);
        int ar_mode = strstr(gn, "_ar32") ? 32 : (strstr(gn, "_ar4") ? 4 : 1);
        GraphExec* target = (ar_mode == 32) ? &sb->g_ar32 : ((ar_mode == 4) ? &sb->g_ar4 : &sb->g_ar1);
        if (bind_graph_dmabuf(api, sb, target, &gs[g], shard_id, ar_mode, dma_fd, dma_ptr, L, !did_kv_init)) return 1;
        did_kv_init = 1;
    }
    return 0;
}

static inline void dma_sync(int fd, uint64_t flags) {
    if (g_use_raw || fd < 0) return;
    struct dma_buf_sync s = { flags };
    ioctl(fd, DMA_BUF_IOCTL_SYNC, &s);
}

static int32_t read_mtp_top2(
    int dma_fd, const uint8_t* dma_ptr, size_t off_vals, size_t off_idx, const ShardBundle* sb,
    int n_chunks, const int32_t* vocab_map, float* out_v0, float* out_v1
) {
    dma_sync(dma_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
    float v0 = -1e30f, v1 = -1e30f;
    int32_t tok0 = 0;
    const uint8_t* vp = dma_ptr + off_vals;
    const uint8_t* ip = dma_ptr + off_idx;
    for (int idx = 0; idx < n_chunks * 2; idx++) {
        float v;
        if (sb->vals_dtype == QNN_DATATYPE_UFIXED_POINT_16) {
            uint16_t q = ((const uint16_t*)vp)[idx];
            v = ((float)((int32_t)q + sb->vals_off)) * sb->vals_sc;
        } else if (sb->vals_dtype == QNN_DATATYPE_UFIXED_POINT_8) {
            uint8_t q = vp[idx];
            v = ((float)((int32_t)q + sb->vals_off)) * sb->vals_sc;
        } else {
            v = ((const float*)vp)[idx];
        }
        int32_t sub = (sb->idx_dtype == QNN_DATATYPE_FLOAT_32)
            ? (int32_t)lrintf(((const float*)ip)[idx])
            : ((const int32_t*)ip)[idx];
        int g = idx >> 1;
        if (v > v0) {
            v1 = v0;
            v0 = v;
            int32_t raw_id = g * ARGMAX_CHUNK_LEN + sub;
            tok0 = vocab_map ? vocab_map[raw_id] : raw_id;
        } else if (v > v1) {
            v1 = v;
        }
    }
    dma_sync(dma_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
    if (out_v0) *out_v0 = v0;
    if (out_v1) *out_v1 = v1;
    return tok0;
}

static int32_t read_next_token_at(
    int dma_fd, const uint8_t* dma_ptr, size_t off_vals, size_t off_idx, const ShardBundle* sb,
    int n_chunks, const int32_t* vocab_map
) {
    dma_sync(dma_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
    int best_g = 0;
    float best_v = -1e30f;
    const uint8_t* vp = dma_ptr + off_vals;
    for (int g = 0; g < n_chunks; g++) {
        float v;
        if (sb->vals_dtype == QNN_DATATYPE_UFIXED_POINT_16) {
            uint16_t q = ((const uint16_t*)vp)[g];
            v = ((float)((int32_t)q + sb->vals_off)) * sb->vals_sc;
        } else if (sb->vals_dtype == QNN_DATATYPE_UFIXED_POINT_8) {
            uint8_t q = vp[g];
            v = ((float)((int32_t)q + sb->vals_off)) * sb->vals_sc;
        } else {
            v = ((const float*)vp)[g];
        }
        if (g == 0 || v > best_v) { best_v = v; best_g = g; }
    }
    const uint8_t* ip = dma_ptr + off_idx;
    int32_t sub = (sb->idx_dtype == QNN_DATATYPE_FLOAT_32)
        ? (int32_t)lrintf(((const float*)ip)[best_g])
        : ((const int32_t*)ip)[best_g];
    dma_sync(dma_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
    int32_t raw_id = best_g * ARGMAX_CHUNK_LEN + sub;
    return vocab_map ? vocab_map[raw_id] : raw_id;
}

static int32_t read_next_token(int dma_fd, const uint8_t* dma_ptr, const DmaLayout* L, const ShardBundle* s4, int n_chunks, const int32_t* vocab_map) {
    return read_next_token_at(dma_fd, dma_ptr, L->off_chunk_vals, L->off_chunk_idx, s4, n_chunks, vocab_map);
}

static void copy_kv_range(uint8_t* ptr, const DmaLayout* L, int l_start, int l_end, int ar_mode, int dst_pos, int count) {
    for (int l = l_start; l < l_end; l++) {
        size_t hd = (size_t)layer_hd(l);
        size_t bytes = (size_t)count * hd * 2;
        size_t dst_off = (size_t)dst_pos * hd * 2;
        const void* ko = ptr + ((ar_mode == 32) ? L->off_k_out_ar32[l] : ((ar_mode == 4) ? L->off_k_out_ar4[l] : L->off_k_out_ar1[l]));
        const void* vo = ptr + ((ar_mode == 32) ? L->off_v_out_ar32[l] : ((ar_mode == 4) ? L->off_v_out_ar4[l] : L->off_v_out_ar1[l]));
        memcpy(ptr + L->off_k_in[l] + dst_off, ko, bytes);
        memcpy(ptr + L->off_v_in[l] + dst_off, vo, bytes);
    }
}

static int32_t* g_rev_map = NULL;
static inline int32_t map_table_row(int32_t tid) {
    if (!g_rev_map) return tid;
    int32_t r = (tid >= 0 && tid < VOCAB_SIZE) ? g_rev_map[tid] : -1;
    return r >= 0 ? r : 0;
}

static void prepare_token_inputs(
    int emb_fd, int ple_fd, const PleCpuModel* ple_cpu, int32_t tid,
    uint16_t* h0_dst, uint16_t* ple_s1a_dst, uint16_t* ple_s1b_dst, uint16_t* ple_s2_dst, uint16_t* ple_s3_dst,
    const ShardBundle* s1a, const ShardBundle* s1b, const ShardBundle* s2, const ShardBundle* s3
) {
    int32_t row_id = map_table_row(tid);
    EmbRec emb_rec;
    PleLayerRec ple_recs[NUM_LAYERS];
    pread(emb_fd, &emb_rec, sizeof(EmbRec), (long)row_id * (long)sizeof(EmbRec));
    pread(ple_fd, ple_recs, sizeof(ple_recs), (long)row_id * (long)sizeof(ple_recs));

    float emb_f[HIDDEN_SIZE];
    float max_e = 1e-6f;
    float esc_w = emb_rec.scale;
    for (int j = 0; j < HIDDEN_SIZE; j++) {
        float v = esc_w * (float)emb_rec.q[j];
        emb_f[j] = v;
        h0_dst[j] = quant_u16(v, s1a->h_in_sc, s1a->h_in_off);
        float av = v < 0.0f ? -v : v;
        if (av > max_e) max_e = av;
    }

    float eq_scale = max_e / 127.0f;
    float inv_eq = 1.0f / eq_scale;
    int8_t eq[HIDDEN_SIZE];
    for (int j = 0; j < HIDDEN_SIZE; j++) {
        int32_t q = (int32_t)lrintf(emb_f[j] * inv_eq);
        if (q < -127) q = -127;
        if (q > 127) q = 127;
        eq[j] = (int8_t)q;
    }

    const float rsqrt2 = 0.7071067811865475f;
    for (int l = 0; l < NUM_LAYERS; l++) {
        float ctx[PLE_DIM];
        float ss = 0.0f;
        int row_base = l * PLE_DIM;
        for (int d = 0; d < PLE_DIM; d++) {
            int row = row_base + d;
            const int8_t* w = ple_cpu->pm_proj_q + (size_t)row * HIDDEN_SIZE;
            int32_t acc = 0;
            for (int j = 0; j < HIDDEN_SIZE; j++) acc += (int32_t)w[j] * (int32_t)eq[j];
            float val = (float)acc * (ple_cpu->pm_proj_scale[row] * eq_scale);
            ctx[d] = val;
            ss += val * val;
        }
        float inv_rms = 1.0f / sqrtf(ss / (float)PLE_DIM + 1e-6f);

        uint16_t* dst; float sc; int32_t off;
        if (l < S1A_LAYERS) {
            dst = ple_s1a_dst + l * PLE_DIM; sc = s1a->ple_sc; off = s1a->ple_off;
        } else if (l < S1_LAYERS) {
            dst = ple_s1b_dst + (l - S1A_LAYERS) * PLE_DIM; sc = s1b->ple_sc; off = s1b->ple_off;
        } else if (l < S1_LAYERS + S2_LAYERS) {
            dst = ple_s2_dst + (l - S1_LAYERS) * PLE_DIM; sc = s2->ple_sc; off = s2->ple_off;
        } else {
            dst = ple_s3_dst + (l - S1_LAYERS - S2_LAYERS) * PLE_DIM; sc = s3->ple_sc; off = s3->ple_off;
        }

        float psc = ple_recs[l].scale;
        const int8_t* pq = ple_recs[l].q;
        for (int d = 0; d < PLE_DIM; d++) {
            float c = ctx[d] * inv_rms * ple_cpu->pm_norm[d];
            float t = psc * (float)pq[d];
            dst[d] = quant_u16((c + t) * rsqrt2, sc, off);
        }
    }
}

static void build_u16_lut(uint16_t* lut, float src_sc, int32_t src_off, float dst_sc, int32_t dst_off) {
    for (int i = 0; i < 65536; i++) {
        float v = ((float)(i + src_off)) * src_sc;
        lut[i] = quant_u16(v, dst_sc, dst_off);
    }
}

static void compute_hnorm_to_mtp(
    const uint16_t* h34_q, float h34_sc, int32_t h34_off,
    const float* fn_w, uint16_t* dst, float dst_sc, int32_t dst_off
) {
    float tmp[HIDDEN_SIZE];
    float ss = 0.0f;
    for (int j = 0; j < HIDDEN_SIZE; j++) {
        float v = ((float)((int32_t)h34_q[j] + h34_off)) * h34_sc;
        tmp[j] = v;
        ss += v * v;
    }
    float inv_rms = 1.0f / sqrtf(ss / (float)HIDDEN_SIZE + 1e-6f);
    for (int j = 0; j < HIDDEN_SIZE; j++) {
        dst[j] = quant_u16(tmp[j] * inv_rms * fn_w[j], dst_sc, dst_off);
    }
}

static void prepare_mtp_emb(int emb_fd, int32_t tid, uint16_t* dst, float dst_sc, int32_t dst_off) {
    int32_t row_id = map_table_row(tid);
    EmbRec rec;
    pread(emb_fd, &rec, sizeof(EmbRec), (long)row_id * (long)sizeof(EmbRec));
    float sc = rec.scale;
    for (int j = 0; j < HIDDEN_SIZE; j++) {
        dst[j] = quant_u16(sc * (float)rec.q[j], dst_sc, dst_off);
    }
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <dir> <prompt_ids.raw> <max_new_tokens> [--profile] [--force-ar1]\n", argv[0]);
        return 1;
    }
    const char* dir = argv[1];
    const char* ids_path = argv[2];
    int max_new = atoi(argv[3]);
    int do_profile = 0, force_ar1 = 0, do_debug = 0, mtp_k = 3, use_64k = 0, use_in96k = 0;
    float mtp_margin = 1.0f, mtp_min_v0 = -1e9f;
    for (int a = 4; a < argc; a++) {
        if (strcmp(argv[a], "--profile") == 0) do_profile = 1;
        else if (strcmp(argv[a], "--force-ar1") == 0) force_ar1 = 1;
        else if (strcmp(argv[a], "--debug") == 0) do_debug = 1;
        else if (strcmp(argv[a], "--raw") == 0) g_use_raw = 1;
        else if (strcmp(argv[a], "--vocab64k") == 0) use_64k = 1;
        else if (strcmp(argv[a], "--vocab-in96k") == 0) use_in96k = 1;
        else if (strcmp(argv[a], "--mtp") == 0 && a + 1 < argc) { mtp_k = atoi(argv[++a]); }
        else if (strcmp(argv[a], "--mtp-margin") == 0 && a + 1 < argc) { mtp_margin = (float)atof(argv[++a]); }
        else if (strcmp(argv[a], "--mtp-v0") == 0 && a + 1 < argc) { mtp_min_v0 = (float)atof(argv[++a]); }
    }

    size_t ids_bytes = 0;
    int32_t* prompt_ids = (int32_t*)read_file_alloc(ids_path, &ids_bytes);
    if (!prompt_ids) return 1;
    int n_prompt = (int)(ids_bytes / sizeof(int32_t));
    if (n_prompt < 1 || n_prompt >= MAX_PAST) {
        fprintf(stderr, "Invalid n_prompt=%d (must be 1..%d)\n", n_prompt, MAX_PAST - 1);
        return 1;
    }

    char p_emb[512], p_ple[512], p_pcpu[512], p_fn[512], p_s1a[512], p_s1b[512], p_s2[512], p_s3[512], p_s4[512], p_mtp[512], p_vm[512];
    snprintf(p_emb, sizeof(p_emb), "%s/embed_int8.bin", dir);
    snprintf(p_ple, sizeof(p_ple), "%s/ple_int8.bin", dir);
    snprintf(p_pcpu, sizeof(p_pcpu), "%s/ple_cpu.bin", dir);
    snprintf(p_fn, sizeof(p_fn), "%s/final_norm.bin", dir);
    snprintf(p_s1a, sizeof(p_s1a), "%s/shard1a_v69.bin", dir);
    snprintf(p_s1b, sizeof(p_s1b), "%s/shard1b_v69.bin", dir);
    snprintf(p_s2, sizeof(p_s2), "%s/shard2_v69.bin", dir);
    snprintf(p_s3, sizeof(p_s3), "%s/shard3_v69.bin", dir);
    snprintf(p_s4, sizeof(p_s4), use_in96k ? "%s/shard4_in96k_v69.bin" : (use_64k ? "%s/shard4_64k_v69.bin" : "%s/shard4_v69.bin"), dir);
    snprintf(p_mtp, sizeof(p_mtp), use_in96k ? "%s/mtp_in96k_v69.bin" : (use_64k ? "%s/mtp_64k_v69.bin" : "%s/mtp_v69.bin"), dir);
    snprintf(p_vm, sizeof(p_vm), use_in96k ? "%s/vocab_map_in96k.bin" : "%s/vocab_map_64k.bin", dir);

    size_t vm_sz = 0;
    int use_pruned = (use_64k || use_in96k);
    int32_t* vocab_map = use_pruned ? (int32_t*)read_file_alloc(p_vm, &vm_sz) : NULL;
    int n_chunks = use_in96k ? 6 : (use_64k ? 4 : ARGMAX_CHUNKS);
    size_t req_vm_sz = (size_t)n_chunks * ARGMAX_CHUNK_LEN * 4;
    if (use_pruned && (!vocab_map || vm_sz < req_vm_sz)) { fprintf(stderr, "Missing vocab_map (%s)\n", p_vm); return 1; }

    size_t fn_sz = 0;
    float* fn_w = (float*)read_file_alloc(p_fn, &fn_sz);
    if (!fn_w && mtp_k > 0) { fprintf(stderr, "Missing final_norm.bin\n"); return 1; }

    int emb_fd = -1, ple_fd = -1;
    if (use_pruned) {
        snprintf(p_emb, sizeof(p_emb), use_in96k ? "%s/embed_int8_in96k.bin" : "%s/embed_int8_64k.bin", dir);
        snprintf(p_ple, sizeof(p_ple), use_in96k ? "%s/ple_int8_in96k.bin" : "%s/ple_int8_64k.bin", dir);
        emb_fd = open(p_emb, O_RDONLY);
        ple_fd = open(p_ple, O_RDONLY);
        if (emb_fd >= 0 && ple_fd >= 0) {
            int n_pruned = n_chunks * ARGMAX_CHUNK_LEN;
            g_rev_map = (int32_t*)malloc(VOCAB_SIZE * sizeof(int32_t));
            for (int i = 0; i < VOCAB_SIZE; i++) g_rev_map[i] = -1;
            for (int i = 0; i < n_pruned; i++) {
                int32_t ot = vocab_map[i];
                if (ot >= 0 && ot < VOCAB_SIZE) g_rev_map[ot] = i;
            }
        } else {
            if (emb_fd >= 0) close(emb_fd);
            if (ple_fd >= 0) close(ple_fd);
            emb_fd = ple_fd = -1;
        }
    }
    if (emb_fd < 0) {
        snprintf(p_emb, sizeof(p_emb), "%s/embed_int8.bin", dir);
        snprintf(p_ple, sizeof(p_ple), "%s/ple_int8.bin", dir);
        emb_fd = open(p_emb, O_RDONLY);
        ple_fd = open(p_ple, O_RDONLY);
    }
    if (emb_fd < 0 || ple_fd < 0) { perror("open embed/ple"); return 1; }

    size_t pcpu_sz = 0;
    uint8_t* pcpu_raw = (uint8_t*)read_file_alloc(p_pcpu, &pcpu_sz);
    if (!pcpu_raw || pcpu_sz < 16 + sizeof(PleCpuModel)) { fprintf(stderr, "Invalid ple_cpu.bin\n"); return 1; }
    const PleCpuModel* ple_cpu = (const PleCpuModel*)(pcpu_raw + 16);

    void* sys_lib = dlopen("libQnnSystem.so", RTLD_NOW | RTLD_LOCAL);
    void* htp_lib = dlopen("libQnnHtp.so", RTLD_NOW | RTLD_LOCAL);
    void* dma_lib = dlopen("libdmabufheap.so", RTLD_NOW | RTLD_LOCAL);
    if (!sys_lib || !htp_lib || !dma_lib) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 1; }

    typedef void* (*CreateAlloc_t)(void);
    typedef int (*Alloc_t)(void*, const char*, size_t, unsigned int, unsigned int);
    typedef void (*FreeAlloc_t)(void*);
    CreateAlloc_t dma_create = (CreateAlloc_t)dlsym(dma_lib, "CreateDmabufHeapBufferAllocator");
    Alloc_t dma_alloc = (Alloc_t)dlsym(dma_lib, "DmabufHeapAlloc");
    FreeAlloc_t dma_free = (FreeAlloc_t)dlsym(dma_lib, "FreeDmabufHeapBufferAllocator");

    DmaLayout L;
    init_layout(&L);
    int dma_fd = -1; uint8_t* dma_ptr = NULL; void* dma_allocator = NULL;
    if (g_use_raw) {
        dma_ptr = (uint8_t*)calloc(1, L.total_size);
    } else {
        dma_allocator = dma_create();
        dma_fd = dma_alloc(dma_allocator, "qcom,system", L.total_size, 0, 0);
        if (dma_fd < 0) dma_fd = dma_alloc(dma_allocator, "system", L.total_size, 0, 0);
        if (dma_fd < 0) { fprintf(stderr, "DmabufHeapAlloc failed (%zu B)\n", L.total_size); return 1; }
        dma_ptr = (uint8_t*)mmap(NULL, L.total_size, PROT_READ | PROT_WRITE, MAP_SHARED, dma_fd, 0);
        if (dma_ptr == MAP_FAILED) { perror("mmap dmabuf"); return 1; }
        fprintf(stderr, "Shared DMA-BUF ready: %zu B (fd=%d)\n", L.total_size, dma_fd);
    }

    typedef Qnn_ErrorHandle_t (*SysGet_t)(const QnnSystemInterface_t***, uint32_t*);
    typedef Qnn_ErrorHandle_t (*HtpGet_t)(const QnnInterface_t***, uint32_t*);
    const QnnSystemInterface_t** sp = NULL; uint32_t ns = 0;
    const QnnInterface_t** hp = NULL; uint32_t nh = 0;
    ((SysGet_t)dlsym(sys_lib, "QnnSystemInterface_getProviders"))(&sp, &ns);
    ((HtpGet_t)dlsym(htp_lib, "QnnInterface_getProviders"))(&hp, &nh);
    const QnnSystemInterface_t* sys = sp[0];
    QNN_INTERFACE_VER_TYPE api = hp[0]->QNN_INTERFACE_VER_NAME;

    QnnSystemContext_Handle_t sys_ctx = NULL;
    sys->QNN_SYSTEM_INTERFACE_VER_NAME.systemContextCreate(&sys_ctx);
    Qnn_LogHandle_t log_h = NULL; Qnn_BackendHandle_t be_h = NULL; Qnn_DeviceHandle_t dev_h = NULL;
    api.logCreate(log_cb, QNN_LOG_LEVEL_ERROR, &log_h);
    api.backendCreate(log_h, NULL, &be_h);
    if (api.deviceCreate) api.deviceCreate(log_h, NULL, &dev_h);

    QnnDevice_Infrastructure_t dev_infra = NULL;
    if (api.deviceGetInfrastructure && api.deviceGetInfrastructure(&dev_infra) == QNN_SUCCESS &&
        dev_infra && dev_infra->infraType == QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF) {
        uint32_t pwr_id = 0;
        if (dev_infra->perfInfra.createPowerConfigId &&
            dev_infra->perfInfra.createPowerConfigId(0, 0, &pwr_id) == QNN_SUCCESS) {
            QnnHtpPerfInfrastructure_PowerConfig_t dcvs = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
            dcvs.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
            dcvs.dcvsV3Config.contextId = pwr_id;
            dcvs.dcvsV3Config.setDcvsEnable = 1; dcvs.dcvsV3Config.dcvsEnable = 0;
            dcvs.dcvsV3Config.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE;
            dcvs.dcvsV3Config.setSleepLatency = 1; dcvs.dcvsV3Config.sleepLatency = 40;
            dcvs.dcvsV3Config.setSleepDisable = 1; dcvs.dcvsV3Config.sleepDisable = 1;
            dcvs.dcvsV3Config.setBusParams = 1;
            dcvs.dcvsV3Config.busVoltageCornerMin = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
            dcvs.dcvsV3Config.busVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
            dcvs.dcvsV3Config.busVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
            dcvs.dcvsV3Config.setCoreParams = 1;
            dcvs.dcvsV3Config.coreVoltageCornerMin = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
            dcvs.dcvsV3Config.coreVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
            dcvs.dcvsV3Config.coreVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
            QnnHtpPerfInfrastructure_PowerConfig_t rpc_poll = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
            rpc_poll.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME;
            rpc_poll.rpcPollingTimeConfig = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_MAX_RPC_POLLING_TIME;
            QnnHtpPerfInfrastructure_PowerConfig_t rpc_lat = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
            rpc_lat.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY;
            rpc_lat.rpcControlLatencyConfig = 100;
            const QnnHtpPerfInfrastructure_PowerConfig_t* cfgs[] = { &dcvs, &rpc_poll, &rpc_lat, NULL };
            dev_infra->perfInfra.setPowerConfig(pwr_id, cfgs);
        }
    }

    dma_sync(dma_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
    ShardBundle s1a = {0}, s1b = {0}, s2 = {0}, s3 = {0}, s4 = {0}, mtp = {0};
    if (load_bundle(p_s1a, 1, sys, sys_ctx, api, be_h, dev_h, dma_fd, dma_ptr, &L, &s1a)) return 1;
    if (load_bundle(p_s1b, 2, sys, sys_ctx, api, be_h, dev_h, dma_fd, dma_ptr, &L, &s1b)) return 1;
    if (load_bundle(p_s2,  3, sys, sys_ctx, api, be_h, dev_h, dma_fd, dma_ptr, &L, &s2))  return 1;
    if (load_bundle(p_s3,  4, sys, sys_ctx, api, be_h, dev_h, dma_fd, dma_ptr, &L, &s3))  return 1;
    if (load_bundle(p_s4,  5, sys, sys_ctx, api, be_h, dev_h, dma_fd, dma_ptr, &L, &s4))  return 1;
    uint16_t *lut_k13 = NULL, *lut_v13 = NULL, *lut_k14 = NULL, *lut_v14 = NULL, *lut_post = NULL, *lut_h34 = NULL;
    if (use_pruned) {
        lut_h34 = (uint16_t*)malloc(65536 * sizeof(uint16_t));
        build_u16_lut(lut_h34, s3.h_out_sc, s3.h_out_off, s4.h_in_sc, s4.h_in_off);
    }
    if (mtp_k > 0) {
        if (load_bundle(p_mtp, 6, sys, sys_ctx, api, be_h, dev_h, dma_fd, dma_ptr, &L, &mtp)) return 1;
        lut_k13 = (uint16_t*)malloc(65536 * sizeof(uint16_t));
        lut_v13 = (uint16_t*)malloc(65536 * sizeof(uint16_t));
        lut_k14 = (uint16_t*)malloc(65536 * sizeof(uint16_t));
        lut_v14 = (uint16_t*)malloc(65536 * sizeof(uint16_t));
        lut_post = (uint16_t*)malloc(65536 * sizeof(uint16_t));
        build_u16_lut(lut_k13, s2.k13_sc, s2.k13_off, mtp.k13_sc, mtp.k13_off);
        build_u16_lut(lut_v13, s2.v13_sc, s2.v13_off, mtp.v13_sc, mtp.v13_off);
        build_u16_lut(lut_k14, s2.k14_sc, s2.k14_off, mtp.k14_sc, mtp.k14_off);
        build_u16_lut(lut_v14, s2.v14_sc, s2.v14_off, mtp.v14_sc, mtp.v14_off);
        build_u16_lut(lut_post, mtp.post_sc, mtp.post_off, mtp.h_in_sc, mtp.h_in_off);
    }
    dma_sync(dma_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);

    uint16_t (*cos_s_lut)[HALF_ROT_S] = malloc((size_t)MAX_PAST * HALF_ROT_S * sizeof(uint16_t));
    uint16_t (*sin_s_lut)[HALF_ROT_S] = malloc((size_t)MAX_PAST * HALF_ROT_S * sizeof(uint16_t));
    uint16_t (*cos_f_lut)[HALF_ROT_F] = malloc((size_t)MAX_PAST * HALF_ROT_F * sizeof(uint16_t));
    uint16_t (*sin_f_lut)[HALF_ROT_F] = malloc((size_t)MAX_PAST * HALF_ROT_F * sizeof(uint16_t));
    double inv_s[HALF_ROT_S], inv_f[HALF_ROT_F];
    for (int j = 0; j < HALF_ROT_S; j++) inv_s[j] = 1.0 / pow(10000.0, (double)(2 * j) / (double)HEAD_DIM_S);
    for (int j = 0; j < HALF_ROT_F; j++) inv_f[j] = 1.0 / pow(1000000.0, (double)(2 * j) / (double)HEAD_DIM_F);
    for (int p = 0; p < MAX_PAST; p++) {
        for (int j = 0; j < HALF_ROT_S; j++) {
            cos_s_lut[p][j] = quant_u16((float)cos((double)p * inv_s[j]), s1a.cos_s_sc, s1a.cos_s_off);
            sin_s_lut[p][j] = quant_u16((float)sin((double)p * inv_s[j]), s1a.sin_s_sc, s1a.sin_s_off);
        }
        for (int j = 0; j < HALF_ROT_F; j++) {
            cos_f_lut[p][j] = quant_u16((float)cos((double)p * inv_f[j]), s1a.cos_f_sc, s1a.cos_f_off);
            sin_f_lut[p][j] = quant_u16((float)sin((double)p * inv_f[j]), s1a.sin_f_sc, s1a.sin_f_off);
        }
    }

    double t_prefill = 0, t_decode = 0;
    double t_s1a = 0, t_s1b = 0, t_s2 = 0, t_s3 = 0, t_s4 = 0, t_kv = 0, t_cpu = 0, t_mtp = 0;
    int n_decode_steps = 0, n_mtp_rounds = 0;
    double t0 = now_ms(), ts, ta;
    printf("TOKENS:");

    int last_valid = 1;
    if (force_ar1) {
        uint16_t* m1 = (uint16_t*)(dma_ptr + L.off_m_ar1);
        dma_sync(dma_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
        memset(m1, 0, (MAX_PAST + 1) * 2);
        m1[MAX_PAST] = 65535;
        dma_sync(dma_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);

        for (int pos = 0; pos < n_prompt; pos++) {
            ts = now_ms();
            dma_sync(dma_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
            prepare_token_inputs(
                emb_fd, ple_fd, ple_cpu, prompt_ids[pos],
                (uint16_t*)(dma_ptr + L.off_h0_ar1),
                (uint16_t*)(dma_ptr + L.off_ple_s1a_ar1),
                (uint16_t*)(dma_ptr + L.off_ple_s1b_ar1),
                (uint16_t*)(dma_ptr + L.off_ple_s2_ar1),
                (uint16_t*)(dma_ptr + L.off_ple_s3_ar1),
                &s1a, &s1b, &s2, &s3
            );
            if (pos > 0) m1[pos - 1] = 65535;
            memcpy(dma_ptr + L.off_coss_ar1, cos_s_lut[pos], HALF_ROT_S * 2);
            memcpy(dma_ptr + L.off_sins_ar1, sin_s_lut[pos], HALF_ROT_S * 2);
            memcpy(dma_ptr + L.off_cosf_ar1, cos_f_lut[pos], HALF_ROT_F * 2);
            memcpy(dma_ptr + L.off_sinf_ar1, sin_f_lut[pos], HALF_ROT_F * 2);
            dma_sync(dma_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
            ta = now_ms(); t_cpu += ta - ts; ts = ta;

            if (api.graphExecute(s1a.g_ar1.gh, s1a.g_ar1.in_t, s1a.g_ar1.n_in, s1a.g_ar1.out_t, s1a.g_ar1.n_out, NULL, NULL) != QNN_SUCCESS) return 1;
            ta = now_ms(); t_s1a += ta - ts; ts = ta;
            if (api.graphExecute(s1b.g_ar1.gh, s1b.g_ar1.in_t, s1b.g_ar1.n_in, s1b.g_ar1.out_t, s1b.g_ar1.n_out, NULL, NULL) != QNN_SUCCESS) return 1;
            ta = now_ms(); t_s1b += ta - ts; ts = ta;
            if (api.graphExecute(s2.g_ar1.gh, s2.g_ar1.in_t, s2.g_ar1.n_in, s2.g_ar1.out_t, s2.g_ar1.n_out, NULL, NULL) != QNN_SUCCESS) return 1;
            ta = now_ms(); t_s2 += ta - ts; ts = ta;
            if (api.graphExecute(s3.g_ar1.gh, s3.g_ar1.in_t, s3.g_ar1.n_in, s3.g_ar1.out_t, s3.g_ar1.n_out, NULL, NULL) != QNN_SUCCESS) return 1;
            ta = now_ms(); t_s3 += ta - ts; ts = ta;

            dma_sync(dma_fd, DMA_BUF_SYNC_START | (DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE));
            copy_kv_range(dma_ptr, &L, 0, S1_LAYERS, 0, pos, 1);
            dma_sync(dma_fd, DMA_BUF_SYNC_END | (DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE));
            ta = now_ms(); t_kv += ta - ts;
        }
    } else for (int chunk_start = 0; chunk_start < n_prompt; chunk_start += AR_PREFILL) {
        int n_valid = n_prompt - chunk_start;
        if (n_valid > AR_PREFILL) n_valid = AR_PREFILL;
        last_valid = n_valid;

        ts = now_ms();
        dma_sync(dma_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
        uint16_t* h0 = (uint16_t*)(dma_ptr + L.off_h0_ar32);
        uint16_t* ps1a = (uint16_t*)(dma_ptr + L.off_ple_s1a_ar32);
        uint16_t* ps1b = (uint16_t*)(dma_ptr + L.off_ple_s1b_ar32);
        uint16_t* ps2 = (uint16_t*)(dma_ptr + L.off_ple_s2_ar32);
        uint16_t* ps3 = (uint16_t*)(dma_ptr + L.off_ple_s3_ar32);
        uint16_t* m32 = (uint16_t*)(dma_ptr + L.off_m_ar32);
        uint16_t* cs = (uint16_t*)(dma_ptr + L.off_coss_ar32);
        uint16_t* ss = (uint16_t*)(dma_ptr + L.off_sins_ar32);
        uint16_t* cf = (uint16_t*)(dma_ptr + L.off_cosf_ar32);
        uint16_t* sf = (uint16_t*)(dma_ptr + L.off_sinf_ar32);

        memset(m32, 0, AR_PREFILL * (MAX_PAST + AR_PREFILL) * 2);
        for (int r = 0; r < AR_PREFILL; r++) {
            int cur_pos = (r < n_valid) ? (chunk_start + r) : 0;
            int32_t tid = (r < n_valid) ? prompt_ids[chunk_start + r] : prompt_ids[chunk_start + n_valid - 1];
            prepare_token_inputs(
                emb_fd, ple_fd, ple_cpu, tid,
                h0 + (size_t)r * HIDDEN_SIZE,
                ps1a + (size_t)r * S1A_LAYERS * PLE_DIM,
                ps1b + (size_t)r * S1B_LAYERS * PLE_DIM,
                ps2 + (size_t)r * S2_LAYERS * PLE_DIM,
                ps3 + (size_t)r * S3_LAYERS * PLE_DIM,
                &s1a, &s1b, &s2, &s3
            );
            memcpy(cs + r * HALF_ROT_S, cos_s_lut[cur_pos], HALF_ROT_S * 2);
            memcpy(ss + r * HALF_ROT_S, sin_s_lut[cur_pos], HALF_ROT_S * 2);
            memcpy(cf + r * HALF_ROT_F, cos_f_lut[cur_pos], HALF_ROT_F * 2);
            memcpy(sf + r * HALF_ROT_F, sin_f_lut[cur_pos], HALF_ROT_F * 2);

            uint16_t* row_m = m32 + (size_t)r * (MAX_PAST + AR_PREFILL);
            if (r < n_valid) {
                for (int p = 0; p < chunk_start; p++) row_m[p] = 65535;
                for (int c = 0; c <= r; c++) row_m[MAX_PAST + c] = 65535;
            } else {
                row_m[MAX_PAST + r] = 65535;
            }
        }
        dma_sync(dma_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
        ta = now_ms(); t_cpu += ta - ts; ts = ta;

        if (api.graphExecute(s1a.g_ar32.gh, s1a.g_ar32.in_t, s1a.g_ar32.n_in, s1a.g_ar32.out_t, s1a.g_ar32.n_out, NULL, NULL) != QNN_SUCCESS) return 1;
        ta = now_ms(); t_s1a += ta - ts; ts = ta;
        if (api.graphExecute(s1b.g_ar32.gh, s1b.g_ar32.in_t, s1b.g_ar32.n_in, s1b.g_ar32.out_t, s1b.g_ar32.n_out, NULL, NULL) != QNN_SUCCESS) return 1;
        ta = now_ms(); t_s1b += ta - ts; ts = ta;
        if (api.graphExecute(s2.g_ar32.gh, s2.g_ar32.in_t, s2.g_ar32.n_in, s2.g_ar32.out_t, s2.g_ar32.n_out, NULL, NULL) != QNN_SUCCESS) return 1;
        ta = now_ms(); t_s2 += ta - ts; ts = ta;
        if (api.graphExecute(s3.g_ar32.gh, s3.g_ar32.in_t, s3.g_ar32.n_in, s3.g_ar32.out_t, s3.g_ar32.n_out, NULL, NULL) != QNN_SUCCESS) return 1;
        ta = now_ms(); t_s3 += ta - ts; ts = ta;

        dma_sync(dma_fd, DMA_BUF_SYNC_START | (DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE));
        copy_kv_range(dma_ptr, &L, 0, S1_LAYERS, 32, chunk_start, n_valid);
        dma_sync(dma_fd, DMA_BUF_SYNC_END | (DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE));
        ta = now_ms(); t_kv += ta - ts;
    }

    if (!force_ar1) {
        ts = now_ms();
        dma_sync(dma_fd, DMA_BUF_SYNC_START | (DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE));
        if (lut_h34) {
            const uint16_t* src = (const uint16_t*)(dma_ptr + L.off_h34_ar32 + (size_t)(last_valid - 1) * HIDDEN_SIZE * 2);
            uint16_t* dst = (uint16_t*)(dma_ptr + L.off_h34_ar1);
            for (int j = 0; j < HIDDEN_SIZE; j++) dst[j] = lut_h34[src[j]];
        } else {
            memcpy(dma_ptr + L.off_h34_ar1, dma_ptr + L.off_h34_ar32 + (size_t)(last_valid - 1) * HIDDEN_SIZE * 2, HIDDEN_SIZE * 2);
        }
        if (do_debug) {
            float tmp[HIDDEN_SIZE];
            struct { size_t off; float sc; int32_t zv; const char* path; } dumps[4] = {
                { L.off_h1ab_ar32 + (size_t)(last_valid-1)*HIDDEN_SIZE*2, s1b.h_in_sc, s1b.h_in_off, "/data/local/tmp/g4_640/dbg_h1ab.raw" },
                { L.off_h12_ar32  + (size_t)(last_valid-1)*HIDDEN_SIZE*2, s2.h_in_sc,  s2.h_in_off,  "/data/local/tmp/g4_640/dbg_h12.raw" },
                { L.off_h23_ar32  + (size_t)(last_valid-1)*HIDDEN_SIZE*2, s3.h_in_sc,  s3.h_in_off,  "/data/local/tmp/g4_640/dbg_h23.raw" },
                { L.off_h34_ar1,                                          s4.h_in_sc,  s4.h_in_off,  "/data/local/tmp/g4_640/dbg_h34.raw" }
            };
            for (int k = 0; k < 4; k++) {
                uint16_t* p = (uint16_t*)(dma_ptr + dumps[k].off);
                for (int j = 0; j < HIDDEN_SIZE; j++) tmp[j] = ((float)((int32_t)p[j] + dumps[k].zv)) * dumps[k].sc;
                void* fp = fopen(dumps[k].path, "wb");
                if (fp) { fwrite(tmp, 4, HIDDEN_SIZE, fp); fclose(fp); }
            }
        }
        dma_sync(dma_fd, DMA_BUF_SYNC_END | (DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE));
        ta = now_ms(); t_cpu += ta - ts; ts = ta;
    } else {
        ts = now_ms();
    }

    if (api.graphExecute(s4.g_ar1.gh, s4.g_ar1.in_t, s4.g_ar1.n_in, s4.g_ar1.out_t, s4.g_ar1.n_out, NULL, NULL) != QNN_SUCCESS) {
        fprintf(stderr, "s4 failed after prefill\n"); return 1;
    }
    ta = now_ms(); t_s4 += ta - ts;

    int32_t next_tok = read_next_token(dma_fd, dma_ptr, &L, &s4, n_chunks, vocab_map);
    printf(" %d", next_tok); fflush(stdout);
    n_decode_steps = 1;
    t_prefill = now_ms() - t0;

    if (next_tok != 106 && next_tok != 1 && next_tok != 50 && max_new > 1) {
      if (mtp_k > 0) {
        if (mtp_k > AR_VERIFY - 1) mtp_k = AR_VERIFY - 1;
        int pos_base = n_prompt;
        int kv_synced = 0;
        uint16_t h_mtp_init[HIDDEN_SIZE];
        dma_sync(dma_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
        compute_hnorm_to_mtp((const uint16_t*)(dma_ptr + L.off_h34_ar1), s3.h_out_sc, s3.h_out_off, fn_w, h_mtp_init, mtp.h_in_sc, mtp.h_in_off);
        dma_sync(dma_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);

        while (n_decode_steps < max_new && pos_base < MAX_PAST) {
            n_mtp_rounds++;
            int n_draft = mtp_k;
            if (pos_base + 1 + n_draft > MAX_PAST) n_draft = MAX_PAST - pos_base - 1;
            if (n_decode_steps + 1 + n_draft > max_new) n_draft = max_new - n_decode_steps - 1;
            if (n_draft < 1) n_draft = 0;

            int32_t drafts[16];
            int actual_drafts = 0;

            // 1) Sync newly committed K13/V13/K14/V14 into MTP KV buffers
            if (kv_synced < pos_base) {
                ts = now_ms();
                dma_sync(dma_fd, DMA_BUF_SYNC_START | (DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE));
                const uint16_t* sk13 = (const uint16_t*)(dma_ptr + L.off_k_in[13]);
                const uint16_t* sv13 = (const uint16_t*)(dma_ptr + L.off_v_in[13]);
                const uint16_t* sk14 = (const uint16_t*)(dma_ptr + L.off_k_in[14]);
                const uint16_t* sv14 = (const uint16_t*)(dma_ptr + L.off_v_in[14]);
                uint16_t* dk13 = (uint16_t*)(dma_ptr + L.off_mtp_k13);
                uint16_t* dv13 = (uint16_t*)(dma_ptr + L.off_mtp_v13);
                uint16_t* dk14 = (uint16_t*)(dma_ptr + L.off_mtp_k14);
                uint16_t* dv14 = (uint16_t*)(dma_ptr + L.off_mtp_v14);
                for (int p = kv_synced; p < pos_base; p++) {
                    size_t o_s = (size_t)p * HEAD_DIM_S;
                    for (int j = 0; j < HEAD_DIM_S; j++) {
                        dk13[o_s + j] = lut_k13[sk13[o_s + j]];
                        dv13[o_s + j] = lut_v13[sv13[o_s + j]];
                    }
                    size_t o_f = (size_t)p * HEAD_DIM_F;
                    for (int j = 0; j < HEAD_DIM_F; j++) {
                        dk14[o_f + j] = lut_k14[sk14[o_f + j]];
                        dv14[o_f + j] = lut_v14[sv14[o_f + j]];
                    }
                }
                uint16_t* mmask = (uint16_t*)(dma_ptr + L.off_mtp_mask);
                memset(mmask, 0, MAX_PAST * 2);
                for (int p = 0; p < pos_base; p++) mmask[p] = 65535;
                dma_sync(dma_fd, DMA_BUF_SYNC_END | (DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE));
                kv_synced = pos_base;
                ta = now_ms(); t_kv += ta - ts;
            }

            // 2) Draft up to n_draft tokens with MTP
            int32_t tok_in = next_tok;
            for (int s = 0; s < n_draft; s++) {
                ts = now_ms();
                dma_sync(dma_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
                prepare_mtp_emb(emb_fd, tok_in, (uint16_t*)(dma_ptr + L.off_mtp_emb), mtp.emb_sc, mtp.emb_off);
                if (s == 0) {
                    memcpy(dma_ptr + L.off_mtp_h, h_mtp_init, HIDDEN_SIZE * 2);
                } else {
                    const uint16_t* post_p = (const uint16_t*)(dma_ptr + L.off_mtp_post);
                    uint16_t* h_dst = (uint16_t*)(dma_ptr + L.off_mtp_h);
                    for (int j = 0; j < HIDDEN_SIZE; j++) h_dst[j] = lut_post[post_p[j]];
                }
                int dpos = pos_base + s;
                memcpy(dma_ptr + L.off_mtp_coss, cos_s_lut[dpos], HALF_ROT_S * 2);
                memcpy(dma_ptr + L.off_mtp_sins, sin_s_lut[dpos], HALF_ROT_S * 2);
                memcpy(dma_ptr + L.off_mtp_cosf, cos_f_lut[dpos], HALF_ROT_F * 2);
                memcpy(dma_ptr + L.off_mtp_sinf, sin_f_lut[dpos], HALF_ROT_F * 2);
                dma_sync(dma_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
                ta = now_ms(); t_cpu += ta - ts; ts = ta;

                if (api.graphExecute(mtp.g_ar1.gh, mtp.g_ar1.in_t, mtp.g_ar1.n_in, mtp.g_ar1.out_t, mtp.g_ar1.n_out, NULL, NULL) != QNN_SUCCESS) return 1;
                ta = now_ms(); t_mtp += ta - ts;

                float v0 = 0.0f, v1 = 0.0f;
                int32_t d_tok = read_mtp_top2(dma_fd, dma_ptr, L.off_mtp_vals, L.off_mtp_idx, &mtp, n_chunks, vocab_map, &v0, &v1);
                drafts[actual_drafts++] = d_tok;
                tok_in = d_tok;
                if (d_tok == 106 || d_tok == 1 || d_tok == 50) break;
                if (s + 1 < n_draft && ((mtp_margin > 0.0f && (v0 - v1) < mtp_margin) || v0 < mtp_min_v0)) break;
            }

            // 3) Verify [next_tok, drafts[0..actual_drafts-1]] in ONE AR=4 pass
            int n_verify = 1 + actual_drafts;
            ts = now_ms();
            dma_sync(dma_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
            uint16_t* m4 = (uint16_t*)(dma_ptr + L.off_m_ar4);
            memset(m4, 0, (size_t)AR_VERIFY * (MAX_PAST + AR_VERIFY) * 2);
            uint16_t* h0 = (uint16_t*)(dma_ptr + L.off_h0_ar4);
            uint16_t* ps1a = (uint16_t*)(dma_ptr + L.off_ple_s1a_ar4);
            uint16_t* ps1b = (uint16_t*)(dma_ptr + L.off_ple_s1b_ar4);
            uint16_t* ps2 = (uint16_t*)(dma_ptr + L.off_ple_s2_ar4);
            uint16_t* ps3 = (uint16_t*)(dma_ptr + L.off_ple_s3_ar4);
            uint16_t* cs = (uint16_t*)(dma_ptr + L.off_coss_ar4);
            uint16_t* ss = (uint16_t*)(dma_ptr + L.off_sins_ar4);
            uint16_t* cf = (uint16_t*)(dma_ptr + L.off_cosf_ar4);
            uint16_t* sf = (uint16_t*)(dma_ptr + L.off_sinf_ar4);
            for (int r = 0; r < AR_VERIFY; r++) {
                uint16_t* row_m = m4 + (size_t)r * (MAX_PAST + AR_VERIFY);
                if (r < n_verify) {
                    int32_t tid = (r == 0) ? next_tok : drafts[r - 1];
                    int cur_pos = pos_base + r;
                    prepare_token_inputs(
                        emb_fd, ple_fd, ple_cpu, tid,
                        h0 + (size_t)r * HIDDEN_SIZE,
                        ps1a + (size_t)r * S1A_LAYERS * PLE_DIM,
                        ps1b + (size_t)r * S1B_LAYERS * PLE_DIM,
                        ps2 + (size_t)r * S2_LAYERS * PLE_DIM,
                        ps3 + (size_t)r * S3_LAYERS * PLE_DIM,
                        &s1a, &s1b, &s2, &s3
                    );
                    memcpy(cs + r * HALF_ROT_S, cos_s_lut[cur_pos], HALF_ROT_S * 2);
                    memcpy(ss + r * HALF_ROT_S, sin_s_lut[cur_pos], HALF_ROT_S * 2);
                    memcpy(cf + r * HALF_ROT_F, cos_f_lut[cur_pos], HALF_ROT_F * 2);
                    memcpy(sf + r * HALF_ROT_F, sin_f_lut[cur_pos], HALF_ROT_F * 2);
                    for (int p = 0; p < pos_base; p++) row_m[p] = 65535;
                    for (int c = 0; c <= r; c++) row_m[MAX_PAST + c] = 65535;
                } else {
                    row_m[MAX_PAST + r] = 65535;
                }
            }
            dma_sync(dma_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
            ta = now_ms(); t_cpu += ta - ts; ts = ta;

            if (api.graphExecute(s1a.g_ar4.gh, s1a.g_ar4.in_t, s1a.g_ar4.n_in, s1a.g_ar4.out_t, s1a.g_ar4.n_out, NULL, NULL) != QNN_SUCCESS) return 1;
            ta = now_ms(); t_s1a += ta - ts; ts = ta;
            if (api.graphExecute(s1b.g_ar4.gh, s1b.g_ar4.in_t, s1b.g_ar4.n_in, s1b.g_ar4.out_t, s1b.g_ar4.n_out, NULL, NULL) != QNN_SUCCESS) return 1;
            ta = now_ms(); t_s1b += ta - ts; ts = ta;
            if (api.graphExecute(s2.g_ar4.gh, s2.g_ar4.in_t, s2.g_ar4.n_in, s2.g_ar4.out_t, s2.g_ar4.n_out, NULL, NULL) != QNN_SUCCESS) return 1;
            ta = now_ms(); t_s2 += ta - ts; ts = ta;
            if (api.graphExecute(s3.g_ar4.gh, s3.g_ar4.in_t, s3.g_ar4.n_in, s3.g_ar4.out_t, s3.g_ar4.n_out, NULL, NULL) != QNN_SUCCESS) return 1;
            ta = now_ms(); t_s3 += ta - ts; ts = ta;

            dma_sync(dma_fd, DMA_BUF_SYNC_START | (DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE));
            copy_kv_range(dma_ptr, &L, 0, S1_LAYERS, AR_VERIFY, pos_base, n_verify);
            dma_sync(dma_fd, DMA_BUF_SYNC_END | (DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE));
            ta = now_ms(); t_kv += ta - ts;

            // 4) Check Shard 4 sequentially on h34_ar4[0..actual_drafts] until first mismatch
            int stop_all = 0;
            for (int s = 0; s <= actual_drafts; s++) {
                ts = now_ms();
                dma_sync(dma_fd, DMA_BUF_SYNC_START | (DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE));
                if (lut_h34) {
                    const uint16_t* src = (const uint16_t*)(dma_ptr + L.off_h34_ar4 + (size_t)s * HIDDEN_SIZE * 2);
                    uint16_t* dst = (uint16_t*)(dma_ptr + L.off_h34_ar1);
                    for (int j = 0; j < HIDDEN_SIZE; j++) dst[j] = lut_h34[src[j]];
                } else {
                    memcpy(dma_ptr + L.off_h34_ar1, dma_ptr + L.off_h34_ar4 + (size_t)s * HIDDEN_SIZE * 2, HIDDEN_SIZE * 2);
                }
                dma_sync(dma_fd, DMA_BUF_SYNC_END | (DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE));
                ta = now_ms(); t_cpu += ta - ts; ts = ta;

                if (api.graphExecute(s4.g_ar1.gh, s4.g_ar1.in_t, s4.g_ar1.n_in, s4.g_ar1.out_t, s4.g_ar1.n_out, NULL, NULL) != QNN_SUCCESS) return 1;
                ta = now_ms(); t_s4 += ta - ts;

                int32_t pred = read_next_token(dma_fd, dma_ptr, &L, &s4, n_chunks, vocab_map);
                printf(" %d", pred); fflush(stdout);
                n_decode_steps++;
                if (pred == 106 || pred == 1 || pred == 50 || n_decode_steps >= max_new) {
                    stop_all = 1;
                    break;
                }
                if (s == actual_drafts || pred != drafts[s]) {
                    next_tok = pred;
                    dma_sync(dma_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
                    compute_hnorm_to_mtp((const uint16_t*)(dma_ptr + L.off_h34_ar4 + (size_t)s * HIDDEN_SIZE * 2), s3.h_out_sc, s3.h_out_off, fn_w, h_mtp_init, mtp.h_in_sc, mtp.h_in_off);
                    dma_sync(dma_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
                    pos_base += (s + 1);
                    break;
                }
            }
            if (stop_all) break;
        }
      } else {
        uint16_t* m1 = (uint16_t*)(dma_ptr + L.off_m_ar1);
        dma_sync(dma_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
        memset(m1, 0, (MAX_PAST + 1) * 2);
        for (int p = 0; p < n_prompt; p++) m1[p] = 65535;
        m1[MAX_PAST] = 65535;
        dma_sync(dma_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);

        for (int pos = n_prompt; pos < n_prompt + max_new - 1 && pos < MAX_PAST; pos++) {
            ts = now_ms();
            dma_sync(dma_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
            prepare_token_inputs(
                emb_fd, ple_fd, ple_cpu, next_tok,
                (uint16_t*)(dma_ptr + L.off_h0_ar1),
                (uint16_t*)(dma_ptr + L.off_ple_s1a_ar1),
                (uint16_t*)(dma_ptr + L.off_ple_s1b_ar1),
                (uint16_t*)(dma_ptr + L.off_ple_s2_ar1),
                (uint16_t*)(dma_ptr + L.off_ple_s3_ar1),
                &s1a, &s1b, &s2, &s3
            );
            if (pos > n_prompt) m1[pos - 1] = 65535;
            memcpy(dma_ptr + L.off_coss_ar1, cos_s_lut[pos], HALF_ROT_S * 2);
            memcpy(dma_ptr + L.off_sins_ar1, sin_s_lut[pos], HALF_ROT_S * 2);
            memcpy(dma_ptr + L.off_cosf_ar1, cos_f_lut[pos], HALF_ROT_F * 2);
            memcpy(dma_ptr + L.off_sinf_ar1, sin_f_lut[pos], HALF_ROT_F * 2);
            dma_sync(dma_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
            ta = now_ms(); t_cpu += ta - ts; ts = ta;

            if (api.graphExecute(s1a.g_ar1.gh, s1a.g_ar1.in_t, s1a.g_ar1.n_in, s1a.g_ar1.out_t, s1a.g_ar1.n_out, NULL, NULL) != QNN_SUCCESS) return 1;
            ta = now_ms(); t_s1a += ta - ts; ts = ta;
            if (api.graphExecute(s1b.g_ar1.gh, s1b.g_ar1.in_t, s1b.g_ar1.n_in, s1b.g_ar1.out_t, s1b.g_ar1.n_out, NULL, NULL) != QNN_SUCCESS) return 1;
            ta = now_ms(); t_s1b += ta - ts; ts = ta;
            if (api.graphExecute(s2.g_ar1.gh, s2.g_ar1.in_t, s2.g_ar1.n_in, s2.g_ar1.out_t, s2.g_ar1.n_out, NULL, NULL) != QNN_SUCCESS) return 1;
            ta = now_ms(); t_s2 += ta - ts; ts = ta;
            if (api.graphExecute(s3.g_ar1.gh, s3.g_ar1.in_t, s3.g_ar1.n_in, s3.g_ar1.out_t, s3.g_ar1.n_out, NULL, NULL) != QNN_SUCCESS) return 1;
            ta = now_ms(); t_s3 += ta - ts; ts = ta;
            if (api.graphExecute(s4.g_ar1.gh, s4.g_ar1.in_t, s4.g_ar1.n_in, s4.g_ar1.out_t, s4.g_ar1.n_out, NULL, NULL) != QNN_SUCCESS) return 1;
            ta = now_ms(); t_s4 += ta - ts; ts = ta;

            dma_sync(dma_fd, DMA_BUF_SYNC_START | (DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE));
            copy_kv_range(dma_ptr, &L, 0, S1_LAYERS, 0, pos, 1);
            dma_sync(dma_fd, DMA_BUF_SYNC_END | (DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE));
            ta = now_ms(); t_kv += ta - ts;

            next_tok = read_next_token(dma_fd, dma_ptr, &L, &s4, n_chunks, vocab_map);
            printf(" %d", next_tok); fflush(stdout);
            n_decode_steps++;
            if (next_tok == 106 || next_tok == 1 || next_tok == 50) break;
        }
      }
    }

    double t1 = now_ms();
    t_decode = (t1 - t0) - t_prefill;
    printf("\nELAPSED_MS: %.1f\n", t1 - t0);
    if (do_profile) {
        int dec_ar1 = n_decode_steps > 1 ? (n_decode_steps - 1) : 0;
        printf("PROFILE (prompt=%d gen=%d): total=%.1fms ttft=%.1fms decode=%.1fms (%.2f tok/s)\n",
               n_prompt, n_decode_steps, t1 - t0, t_prefill, t_decode,
               dec_ar1 > 0 && t_decode > 0 ? (dec_ar1 * 1000.0 / t_decode) : 0.0);
        printf("STAGE_SUM_MS: cpu=%.2f s1a=%.2f s1b=%.2f s2=%.2f s3=%.2f s4=%.2f mtp=%.2f kv=%.2f rounds=%d\n",
               t_cpu, t_s1a, t_s1b, t_s2, t_s3, t_s4, t_mtp, t_kv, n_mtp_rounds);
    }

    if (!g_use_raw) { munmap(dma_ptr, L.total_size); close(dma_fd); dma_free(dma_allocator); }
    else { free(dma_ptr); }
    free(pcpu_raw); free(prompt_ids); close(emb_fd); close(ple_fd);
    return 0;
}

typedef struct { void (**a)(void); void (**b)(void); void (**c)(void); } structors_t;
extern void __libc_init(void*, void(*)(void), int(*)(int,char**,char**), const structors_t*);
void _start_c(void* r) { static const structors_t s = {NULL,NULL,NULL}; __libc_init(r, NULL, (int(*)(int,char**,char**))main, &s); }
__attribute__((naked)) void _start(void) { __asm__ volatile("mov x29,#0\nmov x30,#0\nmov x0,sp\nb _start_c\n"); }
