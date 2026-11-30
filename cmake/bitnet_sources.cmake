# Pinned files from isHuangXin/llama.cpp 390c307752ab78fd8189f359d6954c9ba1be74af
# and microsoft/BitNet 0b341e582afbf9e1011f24744b554c96a3477eb5.
include("${CMAKE_CURRENT_LIST_DIR}/bitnet_hash.cmake")

kev_check_bitnet_source("${KEV_BITNET_LLAMA_DIR}/ggml/src/ggml-cpu/ggml-cpu.c" 181eb04e02e4d27b16d9c887782d05b877dbc9ffc7a3eca66a822ed973d43764)
kev_check_bitnet_source("${KEV_BITNET_LLAMA_DIR}/ggml/src/ggml-cpu/ggml-cpu-i2s.c" dfb9bab59f69ac174b2de7424479506ad2d6874ef1cfdbbe5066db274199fbfb)
kev_check_bitnet_source("${KEV_BITNET_LLAMA_DIR}/ggml/src/ggml-cpu/quants.c" 9521f3ddbfc3132acb1024c48031de77dd5f831690dc5256e9a9f78a56a32ae0)
kev_check_bitnet_source("${KEV_BITNET_LLAMA_DIR}/ggml/src/ggml.c" 318958e4d375bf8ecfa4c1648aa9585ec2d1fe5cf67a51ac163ae84331dd995f)
kev_check_bitnet_source("${KEV_BITNET_LLAMA_DIR}/ggml/src/gguf.cpp" 453dcec63e02206fe049123f984c4254ae6f87c1dc6e61e2d3e4bbcb5051fa3f)
kev_check_bitnet_source("${KEV_BITNET_LLAMA_DIR}/src/llama-context.cpp" 320e79af98267c48265f73869d75b9c858b7a04008584ea453c2124dca0fed7b)
kev_check_bitnet_source("${KEV_BITNET_LLAMA_DIR}/ggml/include/ggml.h" 65e52f1e5f6dcd30ac3a250f12cd6041a57e9f4aeaf75f4fdc284c6be195ba20)
kev_check_bitnet_source("${KEV_BITNET_LLAMA_DIR}/include/llama.h" 2cacffcc40852f536e51a8d46a7b209451dac90d95c85a3ac04edf03d00219c6)
kev_check_bitnet_source("${KEV_BITNET_LLAMA_DIR}/src/llama-ext.h" f391ebf62eb278776a0c02fdcc6e08f6ee941e0111d2365b2cd90352f94f8c93)
kev_check_bitnet_source("${KEV_BITNET_LLAMA_DIR}/ggml/src/ggml-cpu/CMakeLists.txt" 437a0de2af6d0fc3bd1cec962014d2f0a7cd3b7084b6794aad766aee8caa136e)
kev_check_bitnet_source("${KEV_BITNET_DIR}/src/ggml-bitnet-lut.cpp" c98229ab5a1a37f948c205633204b2457114c733f6bab770537244ef49c00443)
kev_check_bitnet_source("${KEV_BITNET_DIR}/include/ggml-bitnet.h" e97bb380a31b2e2884bb652ccefe30163ac7a78e62ae3c161b5dc4e3bd922caf)
