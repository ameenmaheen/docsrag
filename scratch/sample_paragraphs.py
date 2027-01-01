# 20 practice paragraphs about on-device ML on Android (made up for practice).
# Each list position is the paragraph number used in the search results.
SAMPLE = [
    'The GPU delegate runs supported operations on the device graphics processor. It speeds up large convolutional models but may add overhead for tiny models.',
    'NNAPI is the Android neural networks API. It lets the runtime hand work to accelerators such as NPUs, DSPs and GPUs through vendor drivers.',
    'The Hexagon delegate is deprecated. New projects should use the NNAPI delegate or the GPU delegate instead.',
    'XNNPACK is an optimized CPU backend for floating point and quantized models. It is often enabled by default on the CPU path.',
    'Post-training INT8 quantization shrinks a model to about a quarter of its float32 size and usually speeds up CPU inference, at the cost of some accuracy.',
    'Dynamic range quantization stores weights as 8-bit integers but keeps activations in floating point, so no calibration dataset is needed.',
    'Full integer quantization needs a representative dataset so the converter can calibrate activation ranges for every layer.',
    'FP16 quantization halves the model size and works well with the GPU delegate, with little accuracy loss.',
    'Memory-mapping the model file lets the system load pages lazily and share them between processes, which lowers peak memory use at startup.',
    'Allocate input and output buffers once and reuse them in the inference loop. Allocating new arrays per frame triggers garbage collection pauses.',
    'Setting too many interpreter threads can hurt throughput on devices with few big cores, because threads compete for the same cores.',
    'Large model files should be delivered with Play Asset Delivery instead of being bundled into the APK, to keep the install size small.',
    'Run inference on a background thread. Blocking the main thread for more than a few frames causes visible jank in the user interface.',
    'A partial wake lock keeps the CPU running while the screen is off. Hold it only for the duration of the work and always release it.',
    'Batching several inference requests together reduces how often the radio and the CPU wake up, which saves battery on long running tasks.',
    'Foreground services must show a notification. Use them for work the user is aware of, such as live camera analysis.',
    'WorkManager schedules deferrable background work and respects battery optimizations such as Doze mode.',
    'ONNX Runtime Mobile uses execution providers to run models on different hardware. The NNAPI and XNNPACK providers are common on Android.',
    'The first inference call is slower because the runtime builds its execution plan and the delegate compiles kernels. Warm up the model before measuring latency.',
    'Benchmark on real devices rather than emulators, and report median and 95th percentile latency instead of a single average.',
]