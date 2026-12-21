# test-philox: Philox RNG reference dumper.
add_executable(test-philox test-philox.cpp)
target_include_directories(test-philox PRIVATE ${CMAKE_SOURCE_DIR}/src)
if(NOT MSVC)
    target_link_libraries(test-philox PRIVATE m)
endif()

# test-model-store: exercise ModelStore load/evict policies against real GGUFs.
add_executable(test-model-store test-model-store.cpp)
target_link_libraries(test-model-store PRIVATE acestep-core)
link_ggml_backends(test-model-store)

# test-lm-prompt: byte for byte check of Phase 2 LM prompt builders
# against the Qwen3 chat template reference.
add_executable(test-lm-prompt test-lm-prompt.cpp)
target_link_libraries(test-lm-prompt PRIVATE acestep-core)
link_ggml_backends(test-lm-prompt)

# test-lm-phase2-fsq-range: standalone CPU check that Phase 2 audio code
# sampling stays within the 64000-entry FSQ codebook + EOS.
add_executable(test-lm-phase2-fsq-range test-lm-phase2-fsq-range.cpp)
target_include_directories(test-lm-phase2-fsq-range PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/ggml/include
)
if(NOT MSVC)
    target_link_libraries(test-lm-phase2-fsq-range PRIVATE m)
endif()
