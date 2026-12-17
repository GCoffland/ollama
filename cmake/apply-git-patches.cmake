# Idempotent external-source patch applier.
#
# Invocation (from a CMake PATCH_COMMAND):
#   cmake -DPATCH_DIR=<dir of *.patch> [-DPATCH_LABEL=<name>]
#     -P cmake/apply-git-patches.cmake
#
# Every *.patch under PATCH_DIR is applied in numeric filename order in the
# current working directory (which ExternalProject / FetchContent sets to the
# fetched source's SOURCE_DIR). A patch already applied — detected via
# `git apply --reverse --check` — is skipped. This makes re-configuring and
# re-building safe when the source directory outlives its CMake patch stamp.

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

if(IS_DIRECTORY "${_patch_workdir}/.git")
    set(_patch_stamp_dir "${_patch_workdir}/.git/ollama-patches")
else()
    set(_patch_stamp_dir "${_patch_workdir}/.ollama-patches")
endif()
file(MAKE_DIRECTORY "${_patch_stamp_dir}")

file(GLOB_RECURSE _patches "${PATCH_DIR}/*.patch")
set(_patch_entries)
foreach(PATCH_FILE IN LISTS _patches)
    get_filename_component(_patch_name "${PATCH_FILE}" NAME)
    list(APPEND _patch_entries "${_patch_name}|${PATCH_FILE}")
endforeach()

list(SORT _patch_entries)
foreach(_patch_entry IN LISTS _patch_entries)
    string(REGEX REPLACE "^[^|]*\\|" "" PATCH_FILE "${_patch_entry}")
    file(RELATIVE_PATH _patch_rel "${PATCH_DIR}" "${PATCH_FILE}")
    string(REGEX REPLACE "[^A-Za-z0-9._-]" "_" _stamp_key "${_patch_rel}")
    set(_stamp_file "${_patch_stamp_dir}/${_stamp_key}.sha256")
    file(SHA256 "${PATCH_FILE}" _patch_sha)

    if(EXISTS "${_stamp_file}")
        file(READ "${_stamp_file}" _recorded_sha)
        string(STRIP "${_recorded_sha}" _recorded_sha)
        if("${_recorded_sha}" STREQUAL "${_patch_sha}")
            message(STATUS "${PATCH_LABEL}: ${_patch_rel} already applied, skipping")
            continue()
        endif()
    endif()

    # If the patch can be REVERSED cleanly, it's already applied. Record stamp and skip.
    execute_process(
        COMMAND ${CMAKE_COMMAND} -E env ${_git_apply_env}
            ${GIT_EXECUTABLE} apply --reverse --check "${PATCH_FILE}"
        RESULT_VARIABLE _reverse_check
        OUTPUT_QUIET ERROR_QUIET
    )
    if(_reverse_check EQUAL 0)
        file(WRITE "${_stamp_file}" "${_patch_sha}\n")
        message(STATUS "${PATCH_LABEL}: ${_patch_rel} already applied, skipping")
        continue()
    endif()

    # Otherwise, apply forward (falling back to 3-way merge across upstream bumps).
    execute_process(
        COMMAND ${CMAKE_COMMAND} -E env ${_git_apply_env}
            ${GIT_EXECUTABLE} apply --whitespace=nowarn "${PATCH_FILE}"
        RESULT_VARIABLE _apply_result
    )
    if(NOT _apply_result EQUAL 0)
        message(STATUS "${PATCH_LABEL}: direct apply failed for ${_patch_rel}, attempting 3-way merge...")
        execute_process(
            COMMAND ${CMAKE_COMMAND} -E env ${_git_apply_env}
                ${GIT_EXECUTABLE} apply --3way --whitespace=nowarn "${PATCH_FILE}"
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

    file(WRITE "${_stamp_file}" "${_patch_sha}\n")
    message(STATUS "${PATCH_LABEL}: applied ${_patch_rel}")
endforeach()
