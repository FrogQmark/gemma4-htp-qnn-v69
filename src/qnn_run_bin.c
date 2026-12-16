#include <stdint.h>
#include <stddef.h>
#include <stdarg.h>

extern int printf(const char *fmt, ...);
extern int vprintf(const char *fmt, va_list ap);
extern int fflush(void *stream);
extern void *fopen(const char *path, const char *mode);
extern int fseek(void *stream, long offset, int whence);
extern long ftell(void *stream);
extern size_t fread(void *ptr, size_t size, size_t nmemb, void *stream);
extern int fclose(void *stream);
extern void *malloc(size_t size);
extern void free(void *ptr);
extern void *dlopen(const char *filename, int flags);
extern void *dlsym(void *handle, const char *symbol);
extern char *dlerror(void);
extern int setenv(const char *name, const char *value, int overwrite);

#define SEEK_SET 0
#define SEEK_END 2
#define RTLD_NOW 2
#define RTLD_GLOBAL 0x100

typedef uint64_t Qnn_ErrorHandle_t;
typedef void *Qnn_LogHandle_t;
typedef void *Qnn_BackendHandle_t;
typedef void *Qnn_DeviceHandle_t;
typedef void *Qnn_ContextHandle_t;
typedef void *Qnn_GraphHandle_t;
typedef void *Qnn_ProfileHandle_t;
typedef void *Qnn_SignalHandle_t;

typedef void (*QnnLog_Callback_t)(const char *fmt, uint32_t level, uint64_t timestamp, va_list args);

static void my_qnn_log(const char *fmt, uint32_t level, uint64_t timestamp, va_list args) {
    (void)timestamp;
    printf("[QNN L%u] ", level);
    vprintf(fmt, args);
    printf("\n");
}

typedef struct {
    int32_t offset;
    float scale;
} Qnn_ScaleOffset_t;

typedef struct {
    uint32_t encodingDefinition;
    uint32_t quantizationEncoding;
    union {
        Qnn_ScaleOffset_t scaleOffsetEncoding;
        uint8_t pad[32];
    };
} Qnn_QuantizeParams_t;

typedef struct {
    void *data;
    uint32_t dataSize;
} Qnn_ClientBuffer_t;

typedef struct {
    uint32_t id;
    const char *name;
    uint32_t type;
    uint32_t dataFormat;
    uint32_t dataType;
    Qnn_QuantizeParams_t quantizeParams;
    uint32_t rank;
    uint32_t *dimensions;
    uint32_t memType;
    union {
        Qnn_ClientBuffer_t clientBuf;
        uint64_t memHandle;
    };
} Qnn_TensorV1_t;

typedef struct {
    uint32_t version;
    uint32_t pad;
    Qnn_TensorV1_t v1;
} Qnn_Tensor_t;

typedef Qnn_ErrorHandle_t (*QnnInterface_getProviders_fn)(const void ***providerList, uint32_t *numProviders);

int main(int argc, char **argv, char **envp) {
    (void)envp;
    if (argc < 3) {
        printf("Usage: %s <ctx.bin> <graph_name>\n", argc > 0 ? argv[0] : "qnn_run_bin");
        return 1;
    }
    const char *binPath = argv[1];
    const char *graphName = argv[2];
    const char *htpPath = (argc >= 4) ? argv[3] : "/vendor/lib64/libQnnHtp.so";

    setenv("ADSP_LIBRARY_PATH", "/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp", 1);
    setenv("LD_LIBRARY_PATH", "/vendor/lib64:/system/lib64", 1);

    void *f = fopen(binPath, "rb");
    if (!f) { printf("fopen %s failed\n", binPath); return 2; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *buf = malloc((size_t)sz);
    fread(buf, 1, (size_t)sz, f);
    fclose(f);
    printf("Loaded %s (%ld bytes)\n", binPath, sz);

    void *h = dlopen(htpPath, RTLD_NOW | RTLD_GLOBAL);
    if (!h) { printf("dlopen(%s) failed: %s\n", htpPath, dlerror()); return 3; }

    QnnInterface_getProviders_fn getProviders = (QnnInterface_getProviders_fn)dlsym(h, "QnnInterface_getProviders");
    const void **providers = NULL;
    uint32_t numProviders = 0;
    if (getProviders(&providers, &numProviders) != 0 || numProviders == 0) return 4;
    const void *const *fn = (const void *const *)providers[0];

    Qnn_ErrorHandle_t (*logCreate)(QnnLog_Callback_t, uint32_t, Qnn_LogHandle_t *) = fn[30];
    Qnn_ErrorHandle_t (*backendCreate)(Qnn_LogHandle_t, const void **, Qnn_BackendHandle_t *) = fn[6];
    Qnn_ErrorHandle_t (*deviceCreate)(Qnn_LogHandle_t, const void **, Qnn_DeviceHandle_t *) = fn[45];
    Qnn_ErrorHandle_t (*contextCreateFromBinary)(Qnn_BackendHandle_t, Qnn_DeviceHandle_t, const void **, const void *, uint64_t, Qnn_ContextHandle_t *, Qnn_ProfileHandle_t) = fn[18];
    Qnn_ErrorHandle_t (*graphRetrieve)(Qnn_ContextHandle_t, const char *, Qnn_GraphHandle_t *) = fn[27];
    Qnn_ErrorHandle_t (*graphExecute)(Qnn_GraphHandle_t, const Qnn_Tensor_t *, uint32_t, Qnn_Tensor_t *, uint32_t, Qnn_ProfileHandle_t, Qnn_SignalHandle_t) = fn[25];

    Qnn_LogHandle_t logH = NULL;
    logCreate(my_qnn_log, 3, &logH);

    Qnn_BackendHandle_t backendH = NULL;
    if (backendCreate(logH, NULL, &backendH) != 0) return 5;

    Qnn_DeviceHandle_t deviceH = NULL;
    uint32_t htpCfg[16] = {0};
    htpCfg[0] = 2; // QNN_HTP_DEVICE_CONFIG_OPTION_SIGNEDPD
    typedef struct {
        uint32_t option; // 0 = QNN_DEVICE_CONFIG_OPTION_CUSTOM
        uint32_t pad;
        void *customConfig;
    } DevCfg_t;
    DevCfg_t devCfg = { 0, 0, htpCfg };
    const void *devCfgs[2] = { &devCfg, NULL };
    Qnn_ErrorHandle_t devErr = 1;
    for (int pd = 1; pd <= 2 && devErr != 0; pd++) {
        htpCfg[3] = (uint32_t)pd;
        devErr = deviceCreate(logH, devCfgs, &deviceH);
        printf("deviceCreate(opt=2, [3]=%d) err=%llu\n", pd, (unsigned long long)devErr);
    }
    if (devErr != 0) return 6;

    Qnn_ContextHandle_t ctxH = NULL;
    Qnn_ErrorHandle_t err = contextCreateFromBinary(backendH, deviceH, NULL, buf, (uint64_t)sz, &ctxH, NULL);
    printf("contextCreateFromBinary: err=%llu (0x%llx) ctx=%p\n",
           (unsigned long long)err, (unsigned long long)err, ctxH);
    if (err != 0) return 7;

    Qnn_GraphHandle_t graphH = NULL;
    err = graphRetrieve(ctxH, graphName, &graphH);
    printf("graphRetrieve(%s): err=%llu graph=%p\n", graphName, (unsigned long long)err, graphH);
    if (err != 0) return 8;

    uint32_t dims[2] = {1, 4};
    uint8_t in0_buf[4] = {10, 20, 30, 40};
    uint8_t in1_buf[4] = {1, 2, 3, 4};
    uint8_t out_buf[4] = {0, 0, 0, 0};

    Qnn_Tensor_t t_in0 = {0}, t_in1 = {0}, t_out = {0};
    t_in0.version = 1;
    t_in0.v1.name = "in0";
    t_in0.v1.type = 0;
    t_in0.v1.dataType = 0x0408; // UFIXED_POINT_8
    t_in0.v1.quantizeParams.encodingDefinition = 1;
    t_in0.v1.quantizeParams.quantizationEncoding = 1;
    t_in0.v1.quantizeParams.scaleOffsetEncoding.scale = 1.0f;
    t_in0.v1.quantizeParams.scaleOffsetEncoding.offset = 0;
    t_in0.v1.rank = 2;
    t_in0.v1.dimensions = dims;
    t_in0.v1.clientBuf.data = in0_buf;
    t_in0.v1.clientBuf.dataSize = sizeof(in0_buf);

    t_in1 = t_in0;
    t_in1.v1.name = "in1";
    t_in1.v1.clientBuf.data = in1_buf;
    t_in1.v1.clientBuf.dataSize = sizeof(in1_buf);

    t_out = t_in0;
    t_out.v1.name = "out";
    t_out.v1.type = 1;
    t_out.v1.clientBuf.data = out_buf;
    t_out.v1.clientBuf.dataSize = sizeof(out_buf);

    Qnn_Tensor_t inputs[2] = { t_in0, t_in1 };
    Qnn_Tensor_t outputs[1] = { t_out };

    err = graphExecute(graphH, inputs, 2, outputs, 1, NULL, NULL);
    printf("graphExecute: err=%llu out=[%u, %u, %u, %u]\n",
           (unsigned long long)err, out_buf[0], out_buf[1], out_buf[2], out_buf[3]);

    free(buf);
    fflush(NULL);
    return err == 0 ? 0 : 9;
}

typedef struct {
    void (**preinit_array)(void);
    void (**init_array)(void);
    void (**fini_array)(void);
} structors_t;

extern void __libc_init(void *raw_args, void (*onexit)(void), int (*slingshot)(int, char **, char **), const structors_t *structors);

void _start_c(void *raw_args) {
    static const structors_t s = { NULL, NULL, NULL };
    __libc_init(raw_args, NULL, main, &s);
}

__attribute__((naked)) void _start(void) {
    __asm__ volatile(
        "mov x29, #0\n"
        "mov x30, #0\n"
        "mov x0, sp\n"
        "b _start_c\n"
    );
}
