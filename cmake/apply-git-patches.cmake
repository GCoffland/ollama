# Idempotent external-source patch applier.
#
# Invocation (from a CMake PATCH_COMMAND):
#   cmake -DPATCH_DIR=<dir of *.patch> [-DPATCH_LABEL=<name>]
#     -P cmake/apply-git-patches.cmake
#
# Every *.patch under PATCH_DIR is applied in numeric filename order in the
# current working directory (which ExternalProject / FetchContent sets to the
# fetched source's SOURCE_DIR). Applied patches are tracked via cryptographic
# stamps coupling the cumulative patch-set SHA-256 to the actual working-tree
# fingerprint (HEAD commit + tracked diff + untracked files), so both repeated
# builds and ExternalProject git-checkout/reset updates behave accurately.

if(NOT DEFINED PATCH_DIR)
    message(FATAL_ERROR "apply-git-patches.cmake: PATCH_DIR not set")
endif()

if(NOT DEFINED PATCH_LABEL)
    set(PATCH_LABEL "external patches")
endif()

find_package(Git QUIET REQUIRED)

get_filename_component(_patch_workdir "." ABSOLUTE)
get_filename_component(_git_ceiling "${_patch_workdir}" DIRECTORY)
set(_git_apply_env GIT_CEILING_DIRECTORIES=${_git_ceiling})

set(_has_git_repo FALSE)
if(EXISTS "${_patch_workdir}/.git")
    execute_process(
        COMMAND ${CMAKE_COMMAND} -E env ${_git_apply_env}
            ${GIT_EXECUTABLE} rev-parse --git-dir
        WORKING_DIRECTORY "${_patch_workdir}"
        RESULT_VARIABLE _git_dir_res
        OUTPUT_VARIABLE _git_dir_out
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(_git_dir_res EQUAL 0 AND NOT "${_git_dir_out}" STREQUAL "")
        get_filename_component(_actual_git_dir "${_git_dir_out}" ABSOLUTE BASE_DIR "${_patch_workdir}")
        set(_patch_stamp_dir "${_actual_git_dir}/ollama-patches")
        set(_has_git_repo TRUE)
    endif()
endif()

if(NOT _has_git_repo)
    set(_patch_stamp_dir "${_patch_workdir}/.ollama-patches")
endif()
file(MAKE_DIRECTORY "${_patch_stamp_dir}")

function(ollama_compute_workdir_fingerprint out_var)
    if(NOT _has_git_repo)
        set(${out_var} "nogit" PARENT_SCOPE)
        return()
    endif()

    execute_process(
        COMMAND ${CMAKE_COMMAND} -E env ${_git_apply_env}
            ${GIT_EXECUTABLE} rev-parse HEAD
        WORKING_DIRECTORY "${_patch_workdir}"
        RESULT_VARIABLE _head_res
        OUTPUT_VARIABLE _head_sha
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(NOT _head_res EQUAL 0)
        set(${out_var} "nogit" PARENT_SCOPE)
        return()
    endif()

    set(_tmp_diff "${_patch_stamp_dir}/.tmp_workdir_diff")
    execute_process(
        COMMAND ${CMAKE_COMMAND} -E env ${_git_apply_env}
            ${GIT_EXECUTABLE} diff HEAD --binary
        WORKING_DIRECTORY "${_patch_workdir}"
        OUTPUT_FILE "${_tmp_diff}"
        ERROR_QUIET
    )
    if(EXISTS "${_tmp_diff}")
        file(SHA256 "${_tmp_diff}" _diff_sha)
        file(REMOVE "${_tmp_diff}")
    else()
        set(_diff_sha "none")
    endif()

    execute_process(
        COMMAND ${CMAKE_COMMAND} -E env ${_git_apply_env}
            ${GIT_EXECUTABLE} ls-files --others --exclude-standard
        WORKING_DIRECTORY "${_patch_workdir}"
        OUTPUT_VARIABLE _untracked_raw
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )

    set(_untracked_manifest "")
    if(NOT "${_untracked_raw}" STREQUAL "")
        string(REPLACE "\r\n" "\n" _untracked_norm "${_untracked_raw}")
        string(REGEX MATCHALL "[^\n]+" _untracked_list "${_untracked_norm}")
        list(SORT _untracked_list)
        foreach(_uf IN LISTS _untracked_list)
            if(NOT "${_uf}" MATCHES "^\\.ollama-patches")
                set(_uf_abs "${_patch_workdir}/${_uf}")
                if(EXISTS "${_uf_abs}" AND NOT IS_DIRECTORY "${_uf_abs}")
                    file(SHA256 "${_uf_abs}" _uf_sha)
                    string(APPEND _untracked_manifest "${_uf}:${_uf_sha}\n")
                endif()
            endif()
        endforeach()
    endif()

    string(SHA256 _fp "${_head_sha}\n${_diff_sha}\n${_untracked_manifest}")
    set(${out_var} "${_fp}" PARENT_SCOPE)
endfunction()

file(GLOB_RECURSE _patches "${PATCH_DIR}/*.patch")
set(_patch_entries)
foreach(PATCH_FILE IN LISTS _patches)
    get_filename_component(_patch_name "${PATCH_FILE}" NAME)
    list(APPEND _patch_entries "${_patch_name}|${PATCH_FILE}")
endforeach()
list(SORT _patch_entries)

set(_patch_files)
set(_patch_rels)
set(_stamp_files)
set(_patch_shas)
set(_cum_shas)
set(_running_cum "ollama-patch-chain-v2")

foreach(_patch_entry IN LISTS _patch_entries)
    string(REGEX REPLACE "^[^|]*\\|" "" _pfile "${_patch_entry}")
    file(RELATIVE_PATH _prel "${PATCH_DIR}" "${_pfile}")
    string(REGEX REPLACE "[^A-Za-z0-9._-]" "_" _skey "${_prel}")
    set(_sfile "${_patch_stamp_dir}/${_skey}.sha256")
    file(SHA256 "${_pfile}" _psha)
    string(SHA256 _running_cum "${_running_cum}\n${_prel}:${_psha}")

    list(APPEND _patch_files "${_pfile}")
    list(APPEND _patch_rels "${_prel}")
    list(APPEND _stamp_files "${_sfile}")
    list(APPEND _patch_shas "${_psha}")
    list(APPEND _cum_shas "${_running_cum}")
endforeach()

list(LENGTH _patch_files _num_patches)
if(_num_patches EQUAL 0)
    return()
endif()

ollama_compute_workdir_fingerprint(_initial_fp)
set(_matched_prefix 0)

if(NOT "${_initial_fp}" STREQUAL "nogit")
    math(EXPR _idx "${_num_patches} - 1")
    while(_idx GREATER_EQUAL 0)
        list(GET _stamp_files ${_idx} _sfile)
        list(GET _cum_shas ${_idx} _csha)
        if(EXISTS "${_sfile}")
            file(READ "${_sfile}" _recorded)
            string(STRIP "${_recorded}" _recorded)
            if("${_recorded}" STREQUAL "${_csha}:${_initial_fp}")
                math(EXPR _matched_prefix "${_idx} + 1")
                break()
            endif()
        endif()
        math(EXPR _idx "${_idx} - 1")
    endwhile()
    if(_matched_prefix EQUAL 0 AND _has_git_repo AND EXISTS "${_patch_stamp_dir}/.managed_by_ollama")
        # A previously stamped patch chain changed (e.g. branch switch or updated .patch file);
        # reset tracked files back to HEAD so the updated patch series applies cleanly from scratch.
        execute_process(
            COMMAND ${CMAKE_COMMAND} -E env ${_git_apply_env}
                ${GIT_EXECUTABLE} diff --quiet HEAD
            WORKING_DIRECTORY "${_patch_workdir}"
            RESULT_VARIABLE _is_dirty
            OUTPUT_QUIET ERROR_QUIET
        )
        if(NOT _is_dirty EQUAL 0)
            message(STATUS "${PATCH_LABEL}: patch series changed, resetting ${_patch_workdir} to HEAD before re-applying...")
            execute_process(
                COMMAND ${CMAKE_COMMAND} -E env ${_git_apply_env}
                    ${GIT_EXECUTABLE} checkout -- .
                WORKING_DIRECTORY "${_patch_workdir}"
                OUTPUT_QUIET ERROR_QUIET
            )
            file(GLOB _old_stamps "${_patch_stamp_dir}/*.sha256")
            if(_old_stamps)
                file(REMOVE ${_old_stamps})
            endif()
        endif()
    endif()
endif()

if(_has_git_repo)
    file(WRITE "${_patch_stamp_dir}/.managed_by_ollama" "1\n")
endif()

math(EXPR _last_idx "${_num_patches} - 1")
foreach(_i RANGE 0 ${_last_idx})
    list(GET _patch_files ${_i} PATCH_FILE)
    list(GET _patch_rels ${_i} _patch_rel)
    list(GET _stamp_files ${_i} _stamp_file)
    list(GET _patch_shas ${_i} _patch_sha)
    list(GET _cum_shas ${_i} _cum_sha)

    if(_i LESS _matched_prefix)
        message(STATUS "${PATCH_LABEL}: ${_patch_rel} already applied, skipping")
        continue()
    endif()

    if("${_initial_fp}" STREQUAL "nogit" AND EXISTS "${_stamp_file}")
        file(READ "${_stamp_file}" _recorded_sha)
        string(STRIP "${_recorded_sha}" _recorded_sha)
        if("${_recorded_sha}" STREQUAL "${_patch_sha}")
            message(STATUS "${PATCH_LABEL}: ${_patch_rel} already applied, skipping")
            continue()
        endif()
    endif()

    # If the patch can be REVERSED cleanly, it is already applied.
    execute_process(
        COMMAND ${CMAKE_COMMAND} -E env ${_git_apply_env}
            ${GIT_EXECUTABLE} apply --reverse --check "${PATCH_FILE}"
        WORKING_DIRECTORY "${_patch_workdir}"
        RESULT_VARIABLE _reverse_check
        OUTPUT_QUIET ERROR_QUIET
    )
    if(_reverse_check EQUAL 0)
        ollama_compute_workdir_fingerprint(_cur_fp)
        if(NOT "${_cur_fp}" STREQUAL "nogit")
            file(WRITE "${_stamp_file}" "${_cum_sha}:${_cur_fp}\n")
        else()
            file(WRITE "${_stamp_file}" "${_patch_sha}\n")
        endif()
        message(STATUS "${PATCH_LABEL}: ${_patch_rel} already applied, skipping")
        continue()
    endif()

    # Clean stale untracked target files declared as `--- /dev/null` if a prior git reset left them behind.
    if(_has_git_repo)
        file(READ "${PATCH_FILE}" _patch_text)
        string(REPLACE "\r\n" "\n" _patch_text "${_patch_text}")
        string(REGEX MATCHALL "--- /dev/null\n\\+\\+\\+ b/[^\n]+" _new_file_Matches "${_patch_text}")
        foreach(_nf_match IN LISTS _new_file_Matches)
            string(REGEX REPLACE "^--- /dev/null\n\\+\\+\\+ b/" "" _nf_rel "${_nf_match}")
            set(_nf_abs "${_patch_workdir}/${_nf_rel}")
            if(EXISTS "${_nf_abs}")
                execute_process(
                    COMMAND ${CMAKE_COMMAND} -E env ${_git_apply_env}
                        ${GIT_EXECUTABLE} ls-files --error-unmatch "${_nf_rel}"
                    WORKING_DIRECTORY "${_patch_workdir}"
                    RESULT_VARIABLE _is_tracked
                    OUTPUT_QUIET ERROR_QUIET
                )
                if(NOT _is_tracked EQUAL 0)
                    file(REMOVE "${_nf_abs}")
                endif()
            endif()
        endforeach()
    endif()

    # Apply forward (falling back to 3-way merge across upstream bumps).
    execute_process(
        COMMAND ${CMAKE_COMMAND} -E env ${_git_apply_env}
            ${GIT_EXECUTABLE} apply --whitespace=nowarn "${PATCH_FILE}"
        WORKING_DIRECTORY "${_patch_workdir}"
        RESULT_VARIABLE _apply_result
    )
    if(NOT _apply_result EQUAL 0)
        message(STATUS "${PATCH_LABEL}: direct apply failed for ${_patch_rel}, attempting 3-way merge...")
        execute_process(
            COMMAND ${CMAKE_COMMAND} -E env ${_git_apply_env}
                ${GIT_EXECUTABLE} apply --3way --whitespace=nowarn "${PATCH_FILE}"
            WORKING_DIRECTORY "${_patch_workdir}"
            RESULT_VARIABLE _apply_result
        )
    endif()
    if(NOT _apply_result EQUAL 0)
        message(FATAL_ERROR
            "${PATCH_LABEL}: failed to apply ${_patch_rel}\n"
            "The pinned source is neither clean nor compatible with this patch. "
            "Remove the retained source directory (${_patch_workdir}), or "
            "regenerate the patch against the pinned source before retrying.")
    endif()

    ollama_compute_workdir_fingerprint(_post_fp)
    if(NOT "${_post_fp}" STREQUAL "nogit")
        file(WRITE "${_stamp_file}" "${_cum_sha}:${_post_fp}\n")
    else()
        file(WRITE "${_stamp_file}" "${_patch_sha}\n")
    endif()
    message(STATUS "${PATCH_LABEL}: applied ${_patch_rel}")
endforeach()
