#llama_add_compile_flags()

function(llama_build source)
    set(TEST_SOURCES ${source} ${ARGN})

    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_link_libraries(${TEST_TARGET} PRIVATE common)
    install(TARGETS ${TEST_TARGET} RUNTIME)
endfunction()

function(llama_test target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    set(TEST_TARGET ${target})

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# Builds and runs a test source file.
# Optional args:
# - NAME: name of the executable & test target (defaults to the source file name without extension)
# - LABEL: label for the test (defaults to main)
# - ARGS: arguments to pass to the test executable
# - WORKING_DIRECTORY
function(llama_target_and_test source)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_TEST_UNPARSED_ARGUMENTS} get-model.cpp)

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    install(TARGETS ${TEST_TARGET} RUNTIME)
    target_link_libraries(${TEST_TARGET} PRIVATE common)
    add_test(
        NAME ${TEST_TARGET}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_TARGET} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

function(llama_build_and_test source)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_TEST_UNPARSED_ARGUMENTS} get-model.cpp)

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
    target_link_libraries(${TEST_TARGET} PRIVATE common)

    add_test(
        NAME ${TEST_TARGET}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_TARGET} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

llama_build(test-sampling-history.cpp)
llama_test(test-sampling-history)

llama_build(test-ngram-cache.cpp)
llama_test(test-ngram-cache)

llama_build(test-mamba2.cpp)
llama_test(test-mamba2)

llama_build(test-numa-mirror.cpp)
llama_test(test-numa-mirror)
llama_build(test-numa-shard.cpp)
llama_test(test-numa-shard)
llama_build(test-ckpt-lcp.cpp)
llama_test(test-ckpt-lcp)
llama_build(test-window-mask.cpp)
llama_test(test-window-mask)
llama_build(test-replay-cuts.cpp)
llama_test(test-replay-cuts)
llama_build(test-numa-barrier-groups.cpp)
llama_test(test-numa-barrier-groups)
llama_build(test-indexer-block-keep.cpp)
llama_test(test-indexer-block-keep)
if (NOT WIN32)
    llama_build(test-numa-split.cpp)
    llama_test(test-numa-split)
endif()

llama_build(test-flash-attn-threads.cpp)
llama_test(test-flash-attn-threads)
# the same cases with every cache row given to the kernels
llama_test(test-flash-attn-threads NAME test-flash-attn-threads-all-rows)
set_tests_properties(test-flash-attn-threads-all-rows PROPERTIES ENVIRONMENT "GGML_FA_SKIP_MASKED=0")
# and with the rows in view in 2 and in 4 groups, whatever the estimate of the time says
llama_test(test-flash-attn-threads NAME test-flash-attn-threads-1-row-group)
set_tests_properties(test-flash-attn-threads-1-row-group PROPERTIES ENVIRONMENT "GGML_FA_ROW_GROUPS=1")
llama_test(test-flash-attn-threads NAME test-flash-attn-threads-2-row-groups)
set_tests_properties(test-flash-attn-threads-2-row-groups PROPERTIES ENVIRONMENT "GGML_FA_ROW_GROUPS=2")
llama_test(test-flash-attn-threads NAME test-flash-attn-threads-4-row-groups)
set_tests_properties(test-flash-attn-threads-4-row-groups PROPERTIES ENVIRONMENT "GGML_FA_ROW_GROUPS=4")
# and with a number of groups drawn for every node, as when they are compared in a profile
llama_test(test-flash-attn-threads NAME test-flash-attn-threads-drawn-row-groups)
set_tests_properties(test-flash-attn-threads-drawn-row-groups PROPERTIES ENVIRONMENT "GGML_FA_ROW_GROUPS=-1")
# and with a cache in two parts put together before the attention, as it used to be
llama_test(test-flash-attn-threads NAME test-flash-attn-threads-concatenated)
set_tests_properties(test-flash-attn-threads-concatenated PROPERTIES ENVIRONMENT "GGML_LAZY_CONCAT=0")
# the blocks of cache rows that no query row sees left out, against all of them: the same bits
llama_build(test-flash-attn-blocks.cpp)
llama_test(test-flash-attn-blocks)

llama_build(test-indexer-par.cpp)
llama_test(test-indexer-par)
llama_build(test-amx-indexer.cpp)
llama_test(test-amx-indexer)
llama_build(test-indexer-topk.cpp)
llama_test(test-indexer-topk)
# the same cases without the AVX-512 way of iqk_indexer_512.cpp
llama_test(test-indexer-topk NAME test-indexer-topk-other-way)
set_tests_properties(test-indexer-topk-other-way PROPERTIES ENVIRONMENT "GGML_INDEXER_512=0")

# the products of a batch through the tiles of AMX, where the machine has them
llama_build(test-amx-gemm.cpp)
llama_test(test-amx-gemm)
# the threads of a batch take tokens from each other
llama_build(test-amx-share.cpp)
llama_test(test-amx-share)
llama_build(test-engram-add.cpp)
llama_test(test-engram-add)
llama_build(test-experts-join.cpp)
llama_test(test-experts-join)
# the experts of a mixture through the same tiles, against the usual kernels: the same results, bit for bit
# the experts of a batch with bf16 values, on request
llama_build(test-amx-experts-bf16.cpp)
llama_test(test-amx-experts-bf16)
llama_build(test-amx-shared-bf16.cpp)
llama_test(test-amx-shared-bf16)

llama_build(test-amx-experts.cpp)
llama_test(test-amx-experts)
# the attention of a batch through the same tiles (GGML_AMX_ATTN=1), against the sums in double precision
# the rotations of DeepSeek-V4 around its attention, on the way or as nodes
llama_build(test-attn-joined.cpp)
llama_test(test-attn-joined)

# the results of the attention of a batch as bf16 for the products that read them
llama_build(test-results16.cpp)
llama_test(test-results16)

# how sure a drafter is of its tokens, computed with its graph
llama_build(test-draft-rows.cpp)
llama_test(test-draft-rows)

# the small steps of a draft that the threads do on the way, against one after the other
llama_build(test-draft-join.cpp)
llama_test(test-draft-join)

# the tokens of a draft above temperature 0: picked and kept so that the text has the probabilities of the model
llama_build(test-draft-pick.cpp)
llama_test(test-draft-pick)

# passages of the conversation proposed a second time, and the drafter that catches up afterwards
llama_build(test-passages.cpp)
llama_test(test-passages)

# the choice of the experts in one node
llama_build(test-moe-choice.cpp)
llama_test(test-moe-choice)

# the scores of the experts of a batch through AMX, exact where they decide
llama_build(test-moe-scores.cpp)
llama_test(test-moe-scores)

# the attention of a batch on a sliding window through AMX, on request
llama_build(test-amx-window.cpp)
llama_test(test-amx-window)

llama_build(test-amx-attn.cpp)
llama_test(test-amx-attn)

# the last encoder-side layer of DeepSeek-V4.1 on the last tokens of a batch only, against the whole batch
llama_build(test-replay-tail.cpp)
llama_test(test-replay-tail)
llama_test(test-replay-tail NAME test-replay-tail-amx-attn)
set_tests_properties(test-replay-tail-amx-attn PROPERTIES ENVIRONMENT "GGML_AMX_ATTN=1")

# the files of the prompt cache that the server keeps in a directory (--cache-ram-dir): no model needed
llama_build(test-prompt-store.cpp)
llama_test(test-prompt-store)

# GET /progress of the server: what it says as a request goes through a slot, no model needed
llama_build(test-server-progress.cpp)
llama_test(test-server-progress)

# the tools that a client adds during a conversation, declared where they are added (--late-tools): no model needed
llama_build(test-late-tools.cpp)
llama_test(test-late-tools WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})

# the comparison of two token lists as text, which the server makes to choose a slot and a saved prompt: read from
# the beginnings of the lists, it gives what it gives from the whole lists. No model needed
llama_build(test-text-prefix.cpp)
llama_test(test-text-prefix)

# the mark of the tokens of a sequence, which a checkpoint without its compressed rows is checked against
# (LLAMA_STATE_SEQ_FLAGS_PREFIX_IN_PLACE): no model needed
llama_build(test-prefix-mark.cpp)
llama_test(test-prefix-mark)

llama_build(test-serial-nodes.cpp)
llama_test(test-serial-nodes)

llama_build(test-small-ops.cpp)
llama_test(test-small-ops)

llama_build(test-share-rows.cpp)
llama_test(test-share-rows)

# the experts of a few tokens in long runs of rows, the inputs prepared by all the threads, the most likely token
llama_build(test-expert-runs.cpp)
llama_test(test-expert-runs)
# with the barrier of a machine with two sockets, where the threads that wait ask for the experts in advance
llama_test(test-expert-runs NAME test-expert-runs-ahead)
set_tests_properties(test-expert-runs-ahead PROPERTIES ENVIRONMENT "GGML_NUMA_BARRIER=2")

# what the threads that wait ask for in advance, the largest logit by all the threads, how sure the drafter is
# what the CPU backend allocates starts on a cache line, and large results can be written past the caches there
llama_build(test-buffer-align.cpp)
llama_test(test-buffer-align)

# the attention of a few tokens by the plan of the threads, against the grid it replaces, bit by bit
llama_build(test-flash-attn-plan.cpp)
llama_test(test-flash-attn-plan)

llama_build(test-read-ahead.cpp)
llama_test(test-read-ahead)

# the profile is printed when the process exits: both matrix multiplications in one row, the add in another
llama_build(test-profile.cpp)
llama_test(test-profile)
set_tests_properties(test-profile PROPERTIES
    PASS_REGULAR_EXPRESSION "0 run\\(s\\) FAILED.*4 threads[^\n]*: 5 graphs.* 2\\.0 [^\n]*MUL_MAT blk\\.#\\.w\\.weight f32.* 1\\.0 [^\n]*ADD sum-#"
    FAIL_REGULAR_EXPRESSION "FAILED: ")

# build test-tokenizer-0 target once and add many tests
add_executable(test-tokenizer-0 test-tokenizer-0.cpp)
target_link_libraries(test-tokenizer-0 PRIVATE common)
install(TARGETS test-tokenizer-0 RUNTIME)

llama_test(test-tokenizer-0 NAME test-tokenizer-0-bert-bge          ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-bert-bge.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-command-r         ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-command-r.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-coder    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-deepseek-coder.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-llm      ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-deepseek-llm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-falcon            ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-falcon.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gpt-2             ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-gpt-2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-bpe         ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-llama-bpe.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-spm         ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-llama-spm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-mpt               ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-mpt.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-phi-3             ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-phi-3.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen2             ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-qwen2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-refact            ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-refact.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-starcoder         ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-starcoder.gguf)

if (LLAMA_LLGUIDANCE)
    llama_target_and_test(test-grammar-llguidance.cpp ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-llama-bpe.gguf)
endif ()

if (NOT WIN32)
    # these tests are disabled on Windows because they use internal functions not exported with LLAMA_API
    #llama_target_and_test(test-sampling.cpp)
    #llama_target_and_test(test-grammar-parser.cpp)
    #llama_target_and_test(test-grammar-integration.cpp)
    #llama_target_and_test(test-llama-grammar.cpp)
    #llama_target_and_test(test-chat.cpp)
    # TODO: disabled on loongarch64 because the ggml-ci node lacks Python 3.8
    #if (NOT ${CMAKE_SYSTEM_PROCESSOR} MATCHES "loongarch64")
    #    llama_target_and_test(test-json-schema-to-grammar.cpp   WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)
    #    target_include_directories(test-json-schema-to-grammar PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../examples/server)
    #endif()


    # build test-tokenizer-1-bpe target once and add many tests
    # add_executable(test-tokenizer-1-bpe test-tokenizer-1-bpe.cpp)
    # target_link_libraries(test-tokenizer-1-bpe PRIVATE common)
    # install(TARGETS test-tokenizer-1-bpe RUNTIME)

    # TODO: disabled due to slowness
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-aquila    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-aquila.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-falcon    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-falcon.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-2     ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-gpt-2.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-neox  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-gpt-neox.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-llama-bpe ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-llama-bpe.gguf --ignore-merges)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-mpt       ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-mpt.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-refact    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-refact.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-starcoder ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-starcoder.gguf)

    # build test-tokenizer-1-spm target once and add many tests
    # add_executable(test-tokenizer-1-spm test-tokenizer-1-spm.cpp)
    # target_link_libraries(test-tokenizer-1-spm PRIVATE common)
    # install(TARGETS test-tokenizer-1-spm RUNTIME)

    # llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-llama-spm ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-llama-spm.gguf)
    #llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-baichuan  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-baichuan.gguf)

    # llama_target_and_test(test-double-float.cpp) # SLOW
endif()

#llama_build_and_test(test-chat-peg-parser.cpp peg-parser/simple-tokenize.cpp)
llama_build_and_test(test-jinja.cpp)
llama_test(test-jinja NAME test-jinja-py ARGS -py LABEL python)
llama_build_and_test(test-chat-auto-parser.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-chat-template.cpp )
# what the grammar of a tool call lets the model write, for a tool declared as Metabase declares its query builder
llama_build_and_test(test-tool-args-grammar.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
# the copies of a grammar, which share its rules
llama_build_and_test(test-grammar-copy.cpp)
# the removal of tokens from the cells of a cache, block by block, against going through all of them. No model needed
llama_build_and_test(test-cells-seq-rm.cpp)
# the copies that go into a context checkpoint, by several threads
llama_build_and_test(test-checkpoint-copy.cpp)
# the graphs of small batches that a context keeps side by side, without a model
llama_build_and_test(test-graph-slots.cpp)
llama_build_and_test(test-deepseek-api-fields.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-json-partial.cpp )
llama_build_and_test(test-cpu-affinity.cpp )
llama_build_and_test(test-nanbeige-loop.cpp )
#llama_build_and_test(test-log.cpp)
llama_build_and_test(
    test-peg-parser.cpp
    peg-parser/simple-tokenize.cpp
    peg-parser/test-basic.cpp
    peg-parser/test-gbnf-generation.cpp
    peg-parser/test-json-parser.cpp
    peg-parser/test-json-serialization.cpp
    peg-parser/test-python-dict-parser.cpp
    peg-parser/test-unicode.cpp
    peg-parser/tests.h
)
llama_build_and_test(test-regex-partial.cpp)

llama_build_and_test(test-iq4-ks-kt-decode.cpp)
target_include_directories(test-iq4-ks-kt-decode PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)

# llama_target_and_test(test-opt.cpp) # SLOW

llama_target_and_test(test-model-load-cancel.cpp  LABEL "model")
llama_target_and_test(test-autorelease.cpp        LABEL "model")


# dummy executable - not installed
get_filename_component(TEST_TARGET test-c.c NAME_WE)
add_executable(${TEST_TARGET} test-c.c)
target_link_libraries(${TEST_TARGET} PRIVATE llama)

add_executable(test-moe-cache-shares test-moe-cache-shares.cpp)
target_link_libraries(test-moe-cache-shares PRIVATE llama)
target_include_directories(test-moe-cache-shares PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/ggml/include)
add_test(NAME test-moe-cache-shares COMMAND $<TARGET_FILE:test-moe-cache-shares>)
