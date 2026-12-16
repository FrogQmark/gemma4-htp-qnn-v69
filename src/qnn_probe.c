#include <stdint.h>
#include <stddef.h>
#include <stdarg.h>

extern int printf(const char *fmt, ...);
extern int vprintf(const char *fmt, va_list ap);
extern int fflush(void *stream);
extern void exit(int status);
extern void *dlopen(const char *filename, int flags);
extern void *dlsym(void *handle, const char *symbol);
extern char *dlerror(void);
extern int setenv(const char *name, const char *value, int overwrite);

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

// Qnn_Tensor_t (V1)
typedef struct {
    int32_t offset;
    float scale;
} Qnn_ScaleOffset_t;

typedef struct {
    uint32_t encodingDefinition; // 1 = QNN_DEFINITION_DEFINED
    uint32_t quantizationEncoding; // 1 = QNN_QUANTIZATION_ENCODING_SCALE_OFFSET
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
    uint32_t type;       // 0=APP_WRITE, 1=APP_READ, 2=APP_READWRITE, 3=NATIVE, 4=STATIC
    uint32_t dataFormat; // 0=FLAT_BUFFER
    uint32_t dataType;   // 0x0408 = UFIXED_POINT_8, 0x0232 = FLOAT_32
    Qnn_QuantizeParams_t quantizeParams;
    uint32_t rank;
    uint32_t *dimensions;
    uint32_t memType;    // 0 = QNN_TENSORMEMTYPE_RAW
    union {
        Qnn_ClientBuffer_t clientBuf;
        uint64_t memHandle;
    };
} Qnn_TensorV1_t;

typedef struct {
    uint32_t version; // 1 = QNN_TENSOR_VERSION_1
    uint32_t pad;
    Qnn_TensorV1_t v1;
} Qnn_Tensor_t;

// Qnn_OpConfig_t (V1)
typedef struct {
    const char *name;
    const char *packageName;
    const char *typeName;
    uint32_t numOfParams;
    void *params;
    uint32_t numOfInputs;
    Qnn_Tensor_t *inputTensors;
    uint32_t numOfOutputs;
    Qnn_Tensor_t *outputTensors;
} Qnn_OpConfigV1_t;

typedef struct {
    uint32_t version; // 1 = QNN_OPCONFIG_VERSION_1
    uint32_t pad;
    Qnn_OpConfigV1_t v1;
} Qnn_OpConfig_t;

typedef Qnn_ErrorHandle_t (*QnnInterface_getProviders_fn)(const void ***providerList, uint32_t *numProviders);

int main(int argc, char **argv, char **envp) {
    (void)argc; (void)argv; (void)envp;
    setenv("ADSP_LIBRARY_PATH", "/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp", 1);
    setenv("LD_LIBRARY_PATH", "/vendor/lib64:/system/lib64", 1);

    void *h = dlopen("/vendor/lib64/libQnnHtp.so", RTLD_NOW | RTLD_GLOBAL);
    if (!h) { printf("dlopen failed: %s\n", dlerror()); return 1; }

    QnnInterface_getProviders_fn getProviders = (QnnInterface_getProviders_fn)dlsym(h, "QnnInterface_getProviders");
    const void **providers = NULL;
    uint32_t numProviders = 0;
    if (getProviders(&providers, &numProviders) != 0 || numProviders == 0) return 2;

    const void *const *fn = (const void *const *)providers[0];

    // Slots verified from libQnnHtp.so provider[0]:
    // fn[6]=backendCreate, fn[9]=backendGetBuildId, fn[13]=backendFree
    // fn[14]=contextCreate, fn[16]=contextGetBinarySize, fn[19]=contextFree
    // fn[20]=graphCreate, fn[23]=graphAddNode, fn[24]=graphFinalize, fn[25]=graphExecute
    // fn[29]=tensorCreateGraphTensor
    // fn[30]=logCreate, fn[32]=logFree
    // fn[46]=deviceCreate, fn[48]=deviceFree
    Qnn_ErrorHandle_t (*backendGetBuildId)(const char **) = fn[9];
    Qnn_ErrorHandle_t (*logCreate)(QnnLog_Callback_t, uint32_t, Qnn_LogHandle_t *) = fn[30];
    Qnn_ErrorHandle_t (*backendCreate)(Qnn_LogHandle_t, const void **, Qnn_BackendHandle_t *) = fn[6];
    Qnn_ErrorHandle_t (*deviceCreate)(Qnn_LogHandle_t, const void **, Qnn_DeviceHandle_t *) = fn[45];
    Qnn_ErrorHandle_t (*contextCreate)(Qnn_BackendHandle_t, Qnn_DeviceHandle_t, const void **, Qnn_ContextHandle_t *) = fn[14];
    Qnn_ErrorHandle_t (*contextGetBinarySize)(Qnn_ContextHandle_t, uint64_t *) = fn[16];
    Qnn_ErrorHandle_t (*graphCreate)(Qnn_ContextHandle_t, const char *, const void **, Qnn_GraphHandle_t *) = fn[20];
    Qnn_ErrorHandle_t (*tensorCreateGraphTensor)(Qnn_GraphHandle_t, Qnn_Tensor_t *) = fn[29];
    Qnn_ErrorHandle_t (*graphAddNode)(Qnn_GraphHandle_t, Qnn_OpConfig_t) = fn[23];
    Qnn_ErrorHandle_t (*graphFinalize)(Qnn_GraphHandle_t, Qnn_ProfileHandle_t, Qnn_SignalHandle_t) = fn[24];
    Qnn_ErrorHandle_t (*graphExecute)(Qnn_GraphHandle_t, const Qnn_Tensor_t *, uint32_t, Qnn_Tensor_t *, uint32_t, Qnn_ProfileHandle_t, Qnn_SignalHandle_t) = fn[25];

    const char *buildId = NULL;
    Qnn_ErrorHandle_t err = backendGetBuildId(&buildId);
    printf("backendGetBuildId: err=%llu id=%s\n", (unsigned long long)err, buildId ? buildId : "(null)");

    Qnn_LogHandle_t logH = NULL;
    err = logCreate(my_qnn_log, 3 /* INFO */, &logH);
    printf("logCreate: err=%llu\n", (unsigned long long)err);

    Qnn_BackendHandle_t backendH = NULL;
    err = backendCreate(logH, NULL, &backendH);
    printf("backendCreate: err=%llu handle=%p\n", (unsigned long long)err, backendH);
    if (err != 0) return 3;

    Qnn_DeviceHandle_t deviceH = NULL;
    err = deviceCreate(logH, NULL, &deviceH);
    printf("deviceCreate: err=%llu handle=%p\n", (unsigned long long)err, deviceH);
    if (err != 0) return 4;

    Qnn_ContextHandle_t ctxH = NULL;
    err = contextCreate(backendH, deviceH, NULL, &ctxH);
    printf("contextCreate: err=%llu handle=%p\n", (unsigned long long)err, ctxH);
    if (err != 0) return 5;

    Qnn_GraphHandle_t graphH = NULL;
    err = graphCreate(ctxH, "add_test", NULL, &graphH);
    printf("graphCreate: err=%llu handle=%p\n", (unsigned long long)err, graphH);
    if (err != 0) return 6;

    uint32_t dims[2] = {1, 4};
    uint8_t in0_buf[4] = {10, 20, 30, 40};
    uint8_t in1_buf[4] = {1, 2, 3, 4};
    uint8_t out_buf[4] = {0, 0, 0, 0};

    Qnn_Tensor_t t_in0 = {0}, t_in1 = {0}, t_out = {0};
    t_in0.version = 1;
    t_in0.v1.name = "in0";
    t_in0.v1.type = 0; // APP_WRITE
    t_in0.v1.dataType = 0x0408; // QNN_DATATYPE_UFIXED_POINT_8
    t_in0.v1.quantizeParams.encodingDefinition = 1;
    t_in0.v1.quantizeParams.quantizationEncoding = 1;
    t_in0.v1.quantizeParams.scaleOffsetEncoding.scale = 1.0f;
    t_in0.v1.quantizeParams.scaleOffsetEncoding.offset = 0;
    t_in0.v1.rank = 2;
    t_in0.v1.dimensions = dims;
    t_in0.v1.memType = 0;
    t_in0.v1.clientBuf.data = in0_buf;
    t_in0.v1.clientBuf.dataSize = sizeof(in0_buf);

    t_in1 = t_in0;
    t_in1.v1.name = "in1";
    t_in1.v1.clientBuf.data = in1_buf;
    t_in1.v1.clientBuf.dataSize = sizeof(in1_buf);

    t_out = t_in0;
    t_out.v1.name = "out";
    t_out.v1.type = 1; // APP_READ
    t_out.v1.clientBuf.data = out_buf;
    t_out.v1.clientBuf.dataSize = sizeof(out_buf);

    err = tensorCreateGraphTensor(graphH, &t_in0);
    printf("tensor(in0): err=%llu id=%u\n", (unsigned long long)err, t_in0.v1.id);
    err = tensorCreateGraphTensor(graphH, &t_in1);
    printf("tensor(in1): err=%llu id=%u\n", (unsigned long long)err, t_in1.v1.id);
    err = tensorCreateGraphTensor(graphH, &t_out);
    printf("tensor(out): err=%llu id=%u\n", (unsigned long long)err, t_out.v1.id);

    Qnn_Tensor_t inputs[2] = { t_in0, t_in1 };
    Qnn_Tensor_t outputs[1] = { t_out };
    Qnn_OpConfig_t op = {0};
    op.version = 1;
    op.v1.name = "add0";
    op.v1.packageName = "qti.aisw";
    op.v1.typeName = "ElementWiseAdd";
    op.v1.numOfInputs = 2;
    op.v1.inputTensors = inputs;
    op.v1.numOfOutputs = 1;
    op.v1.outputTensors = outputs;

    err = graphAddNode(graphH, op);
    printf("graphAddNode: err=%llu\n", (unsigned long long)err);
    if (err != 0) return 7;

    err = graphFinalize(graphH, NULL, NULL);
    printf("graphFinalize: err=%llu\n", (unsigned long long)err);
    if (err != 0) return 8;

    uint64_t binSize = 0;
    err = contextGetBinarySize(ctxH, &binSize);
    printf("contextGetBinarySize: err=%llu size=%llu bytes\n", (unsigned long long)err, (unsigned long long)binSize);

    err = graphExecute(graphH, inputs, 2, outputs, 1, NULL, NULL);
    printf("graphExecute: err=%llu out=[%u, %u, %u, %u]\n",
           (unsigned long long)err, out_buf[0], out_buf[1], out_buf[2], out_buf[3]);

    fflush(NULL);
    return 0;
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
