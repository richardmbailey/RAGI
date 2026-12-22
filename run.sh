#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
APP_ROOT="${PROJECT_ROOT}"
LIBRARY_ROOT="${SUPER_RAG_LIBRARY_ROOT:-}"
RAGI_RELEASE_ID="v0.1"

if [[ ! -f "${APP_ROOT}/pyproject.toml" || ! -d "${APP_ROOT}/src/super_rag" ]]; then
    printf 'Could not find RAGI in %s\n' "${APP_ROOT}" >&2
    printf 'Run this script from the RAGI repository root.\n' >&2
    exit 1
fi

cd "${APP_ROOT}"
# Always load the code beside this launcher, even from a development shell
# whose Python search path points at a different RAGI checkout.
export PYTHONPATH="${APP_ROOT}/src"

default_application_profile="ragi-application-v0.42"
selected_application_profile="${SUPER_RAG_APPLICATION_PROFILE:-${default_application_profile}}"
selected_semantic_profile=""
selected_retrieval_profile=""
specialisation_enabled="${RAGI_SPECIALISATION:-on}"
specialisation_utility_enabled="${RAGI_SPECIALISATION_UTILITY:-on}"
specialisation_learning_enabled="${RAGI_SPECIALISATION_LEARNING:-on}"
application_was_explicit=false
application_args=(--application-profile "${selected_application_profile}")
use_default_application=true
use_configured_saved_body_root=true
use_configured_evidence_lane=true
retrieval_args=(
    --retrieval-profile ragi-bm25-paragraph-requirement-wave.v1
)
use_default_retrieval=true
codex_client_admission_args=(
    --codex-client-admission compatible-revision
)
use_default_codex_client_admission=true
display_host=127.0.0.1
display_port=8765
explicit_root=""
explicit_pdf=false
full_text_allowed=true
previous_argument=
for argument in "$@"; do
    if [[ "${previous_argument}" == --root ]]; then
        explicit_root="$argument"
    elif [[ "${previous_argument}" == --host ]]; then
        display_host="${argument}"
    elif [[ "${previous_argument}" == --port ]]; then
        display_port="${argument}"
    elif [[ "${previous_argument}" == --application-profile ]]; then
        selected_application_profile="${argument}"
        application_was_explicit=true
    elif [[ "${previous_argument}" == --semantic-profile ]]; then
        selected_semantic_profile="${argument}"
    elif [[ "${previous_argument}" == --retrieval-profile ]]; then
        selected_retrieval_profile="${argument}"
    fi
    case "${argument}" in
        --root=*) explicit_root="${argument#--root=}" ;;
        --pdf-extractor|--pdf-extractor=*|--marker-policy|--marker-policy=*) explicit_pdf=true ;;
        --rollback-unified-chat|--disable-project-selection) full_text_allowed=false ;;
        --host=*) display_host="${argument#--host=}" ;;
        --port=*) display_port="${argument#--port=}" ;;
        --application-profile=*)
            selected_application_profile="${argument#--application-profile=}"
            application_was_explicit=true
            ;;
        --semantic-profile=*) selected_semantic_profile="${argument#--semantic-profile=}" ;;
        --retrieval-profile=*) selected_retrieval_profile="${argument#--retrieval-profile=}" ;;
    esac
    previous_argument="${argument}"
    if [[ "${argument}" == --reader-variant || "${argument}" == --reader-variant=* \
        || "${argument}" == --reader-backend || "${argument}" == --reader-backend=* \
        || "${argument}" == --reader-candidate-registry \
        || "${argument}" == --reader-candidate-registry=* \
        || "${argument}" == --reader-candidate-id \
        || "${argument}" == --reader-candidate-id=* ]]; then
        use_default_application=false
        use_default_codex_client_admission=false
    fi
    if [[ "${argument}" == --application-profile \
        || "${argument}" == --application-profile=* ]]; then
        use_default_application=false
        application_was_explicit=true
    fi
    if [[ "${argument}" == --semantic-profile \
        || "${argument}" == --semantic-profile=* ]]; then
        use_default_application=false
    fi
    if [[ "${argument}" == --saved-body-root \
        || "${argument}" == --saved-body-root=* ]]; then
        use_configured_saved_body_root=false
    fi
    if [[ "${argument}" == --codex-client-admission \
        || "${argument}" == --codex-client-admission=* ]]; then
        use_default_codex_client_admission=false
    fi
    if [[ "${argument}" == --evidence-lane-profile \
        || "${argument}" == --evidence-lane-profile=* ]]; then
        use_configured_evidence_lane=false
    fi
done

effective_application_profile=""
if ${use_default_application} || ${application_was_explicit}; then
    effective_application_profile="${selected_application_profile}"
fi

validate_on_off() {
    local name="$1"
    local value="$2"

    if [[ "${value}" != on && "${value}" != off ]]; then
        printf "%s must be 'on' or 'off' (received: %s).\n" "${name}" "${value}" >&2
        return 2
    fi
}

evidence_lane_args=()
specialisation_summary="controlled by custom component configuration"
specialisation_learning_summary="controlled by custom component configuration"
if ! ${use_configured_evidence_lane}; then
    specialisation_summary="explicit evidence-lane profile"
    specialisation_learning_summary="controlled by explicit profile"
elif [[ -n "${effective_application_profile}" ]]; then
    validate_on_off RAGI_SPECIALISATION "${specialisation_enabled}"
    validate_on_off RAGI_SPECIALISATION_UTILITY "${specialisation_utility_enabled}"
    validate_on_off RAGI_SPECIALISATION_LEARNING "${specialisation_learning_enabled}"
    if [[ "${specialisation_enabled}" == off \
        && "${specialisation_utility_enabled}" == on ]]; then
        printf 'RAGI_SPECIALISATION_UTILITY=on requires RAGI_SPECIALISATION=on.\n' >&2
        exit 2
    fi

    if [[ "${specialisation_learning_enabled}" == on ]]; then
        specialisation_learning_summary=on
        if [[ "${specialisation_utility_enabled}" == on ]]; then
            selected_evidence_lane_profile="ragi-evidence-lanes-utility-seed-production.v1"
        elif [[ "${specialisation_enabled}" == on ]]; then
            selected_evidence_lane_profile="ragi-evidence-lanes-semantic-seed-production.v1"
        else
            selected_evidence_lane_profile="ragi-evidence-lanes-production.v1"
        fi
    else
        specialisation_learning_summary=off
        if [[ "${specialisation_utility_enabled}" == on ]]; then
            selected_evidence_lane_profile="ragi-evidence-lanes-utility-seed-evaluation.v1"
        elif [[ "${specialisation_enabled}" == on ]]; then
            selected_evidence_lane_profile="ragi-evidence-lanes-semantic-seed-evaluation.v1"
        else
            selected_evidence_lane_profile="ragi-evidence-lanes-evaluation-111-shortcut-1.v1"
        fi
    fi
    evidence_lane_args=(--evidence-lane-profile "${selected_evidence_lane_profile}")

    if [[ "${specialisation_utility_enabled}" == on ]]; then
        specialisation_summary="semantic matching and proven-utility priority"
    elif [[ "${specialisation_enabled}" == on ]]; then
        specialisation_summary="semantic matching only"
    else
        specialisation_summary="off"
    fi
fi

requires_embedding_model=false
requires_ollama_semantic_model=false
case "${effective_application_profile}" in
    ragi-application-v0.42|ragi-application-v0.41|ragi-application-v0.4|\
    ragi-application-v0.4-planning-repair.v1|\
    ragi-application-v0.3|ragi-application-v0.3-contract-review.v1|\
    ragi-application-v0.3-planning-repair.v1|\
    ragi-application-v0.3-proportionate-usefulness.v1|\
    ragi-application-v0.1-conversation.v1|ragi-application-v0.1|\
    ragi-application-v0.21-claim-bound-draft.v1|\
    ragi-application-v0.21-checkpoint-first.v1|\
    ragi-application-v0.21-luna-medium.v1|\
    ragi-application-v0.21-claim-closure-reliability.v1|\
    ragi-application-v0.21-verbatim-claim.v1|\
    ragi-application-v0.21-source-span-claim.v1|\
    ragi-application-codex-semantic-v45|ragi-application-codex-semantic-v46|\
    ragi-application-codex-semantic-v47|ragi-application-codex-semantic-v48)
        requires_embedding_model=true
        ;;
    ragi-application-local-ollama-v1)
        requires_ollama_semantic_model=true
        ;;
esac
if [[ "${selected_retrieval_profile}" == ragi-learned-* ]]; then
    requires_embedding_model=true
fi
if [[ "${selected_semantic_profile}" == ragi-ollama-semantic-pipeline.* ]]; then
    requires_ollama_semantic_model=true
fi

# Keep the examples in their own sibling directory. Never install into a path
# from a shell variable, a local pointer or an explicit command-line argument.
bundled_library="${PROJECT_ROOT}-example-library"
use_examples=false
if [[ -n "$explicit_root" ]]; then
    LIBRARY_ROOT="$explicit_root"
elif [[ -e examples || -L examples || -e scripts/install_examples.py ]]; then
    if ! "$use_configured_saved_body_root"; then
        echo "Specify --root as well as --saved-body-root to use a separate library." >&2
        exit 2
    fi
    if [[ -L "$bundled_library" || -L "$bundled_library/state" || -L "$bundled_library/state/ragi-examples.json" ]]; then
        echo "The example library and its settings must not be symbolic links." >&2
        exit 1
    fi
    use_examples=true
    LIBRARY_ROOT="$bundled_library"
elif [[ -z "$LIBRARY_ROOT" && -f .ragi-library-root ]]; then
    LIBRARY_ROOT="$(cat .ragi-library-root)"
    if [[ "$LIBRARY_ROOT" != /* || ! -d "$LIBRARY_ROOT" ]]; then
        printf 'The library in .ragi-library-root must be an existing absolute directory: %s\n' "$LIBRARY_ROOT" >&2
        exit 1
    fi
fi
LIBRARY_ROOT="${LIBRARY_ROOT:-${PROJECT_ROOT}-library-data}"
if "$use_examples" || [[ -f "$LIBRARY_ROOT/state/ragi-examples.json" ]]; then
    unset RAGI_SAVED_BODY_ROOT
fi

source ./setup.sh
if [[ "$OSTYPE" == darwin* && "$effective_application_profile" == "$default_application_profile" ]]; then
    ragi_setup "$LIBRARY_ROOT" || exit 1
elif ! ragi_setup_runtime; then
    ragi_setup_plan_runtime || exit 1
    if [[ "$OSTYPE" == darwin* || -e .venv ]]; then
        ragi_setup_confirm "Set up the local RAGI environment using uv?" || exit 1
    fi
    ragi_setup_sync_runtime || exit 1
fi
if "$use_examples"; then
    .venv/bin/python scripts/install_examples.py "$PROJECT_ROOT" "$LIBRARY_ROOT"
fi
pdf_args=()
if [[ "$OSTYPE" == darwin* ]] && ! "$explicit_pdf"; then
    extractor="$(ragi_pdf_extractor "$LIBRARY_ROOT")"
    pdf_args=(--pdf-extractor "$extractor")
fi

ollama_tags=""
ollama_available=false
ollama_autostart="${RAGI_OLLAMA_AUTOSTART:-on}"
ollama_executable="${RAGI_OLLAMA_EXECUTABLE:-}"
ollama_log_file="${RAGI_OLLAMA_LOG_FILE:-${LIBRARY_ROOT}/logs/ollama.log}"

probe_ollama() {
    if ollama_tags="$(curl --fail --silent --show-error --max-time 2 \
        http://127.0.0.1:11434/api/tags 2>/dev/null)"; then
        ollama_available=true
        return 0
    fi
    ollama_available=false
    return 1
}

start_ollama() {
    local attempt
    local log_directory
    local started_pid

    if [[ -n "${ollama_executable}" ]]; then
        if [[ ! -x "${ollama_executable}" ]]; then
            printf 'Ollama cannot be started because RAGI_OLLAMA_EXECUTABLE is not executable: %s\n' \
                "${ollama_executable}" >&2
            return 1
        fi
    elif ! ollama_executable="$(command -v ollama 2>/dev/null)"; then
        printf 'Ollama cannot be started because its command-line executable is not installed.\n' >&2
        return 1
    fi

    log_directory="$(dirname "${ollama_log_file}")"
    if ! mkdir -p "${log_directory}"; then
        printf 'Ollama cannot be started because its log directory could not be created: %s\n' \
            "${log_directory}" >&2
        return 1
    fi

    printf 'Ollama service: starting with %s\n' "${ollama_executable}"
    nohup "${ollama_executable}" serve </dev/null >>"${ollama_log_file}" 2>&1 &
    started_pid=$!

    for attempt in {1..50}; do
        if probe_ollama; then
            printf 'Ollama service: started (PID %s; log: %s)\n' \
                "${started_pid}" "${ollama_log_file}"
            return 0
        fi
        if ! kill -0 "${started_pid}" 2>/dev/null; then
            break
        fi
        sleep 0.2
    done

    if probe_ollama; then
        printf 'Ollama service: ready (log: %s)\n' "${ollama_log_file}"
        return 0
    fi
    printf 'Ollama did not become ready. Review its log: %s\n' "${ollama_log_file}" >&2
    return 1
}

check_ollama() {
    if ! command -v curl >/dev/null 2>&1; then
        printf 'Ollama preflight: unavailable (curl is not installed)\n'
        printf 'Install curl so RAGI can check the local Ollama service. The web app will still start.\n' >&2
        return
    fi
    if probe_ollama; then
        return
    fi
    validate_on_off RAGI_OLLAMA_AUTOSTART "${ollama_autostart}"
    if [[ "${ollama_autostart}" == on ]] && start_ollama; then
        return
    fi
    printf 'Ollama service: unavailable\n'
    printf 'Start Ollama before ingesting or searching documents. The web app will still start, but local model work will remain unavailable.\n' >&2
    if [[ -n "${ollama_executable}" ]] || command -v ollama >/dev/null 2>&1; then
        printf 'Recovery: open the Ollama application or run: ollama serve\n' >&2
    else
        printf 'Recovery: install Ollama, then start it before restarting RAGI.\n' >&2
    fi
}

ollama_has_model() {
    local model="$1"
    local compact_tags

    compact_tags="$(printf '%s' "${ollama_tags}" | tr -d '[:space:]')"
    [[ "${compact_tags}" == *"\"name\":\"${model}\""* ]]
}

report_required_ollama_model() {
    local label="$1"
    local model="$2"

    if ! ${ollama_available}; then
        printf '%s: unavailable\n' "${label}"
    elif ollama_has_model "${model}"; then
        printf '%s: model listed (RAGI checks compatibility at startup)\n' "${label}"
    else
        printf '%s: model missing\n' "${label}"
        printf 'Recovery: ollama pull %s\n' "${model}" >&2
    fi
}

print_launch_summary() {
    local composition_release="${RAGI_RELEASE_ID}"
    printf '\nResolved RAGI setup\n'
    printf 'Release: RAGI %s\n' "${RAGI_RELEASE_ID}"
    printf 'Application folder: %s\n' "${APP_ROOT}"
    case "${effective_application_profile}" in
        ragi-application-v0.42|ragi-application-v0.41)
            if [[ "${effective_application_profile}" == ragi-application-v0.41 ]]; then
                composition_release="v0.41"
            fi
            printf 'Application: RAGI %s (%s)\n' "${composition_release}" \
                "${effective_application_profile}"
            if [[ "${effective_application_profile}" == ragi-application-v0.42 \
                && -f "${LIBRARY_ROOT}/state/reasoning-model.json" ]]; then
                printf 'Semantic provider: saved library choice (see Status & Settings → Reasoning model)\n'
            elif [[ "${effective_application_profile}" == ragi-application-v0.42 ]]; then
                printf 'Semantic provider: Codex CLI · gpt-6.2-sol · high\n'
            else
                printf 'Semantic provider: Codex CLI · gpt-5.6-sol · medium\n'
            fi
            if "${full_text_allowed}" && [[ "${effective_application_profile}" == ragi-application-v0.42 &&
                    -z "${selected_semantic_profile}" ]]; then
                printf 'Chat: full-text reading of one Topic with independent review\n'
                printf 'Chat defaults to GPT-6.2 Sol at high effort. The default time allowance is 60 minutes.\n'
                printf 'Your selected model receives the question, titles and all permitted extracted text when it fits.\n'
                printf 'For larger Topics, RAGI searches locally by meaning and keywords and sends selected texts.\n'
                printf 'Your selected model also receives any Topic guidance you apply to that question.\n'
                printf 'The following search settings do not select or shorten the text used by Chat.\n'
            else
                printf 'Retrieval: BM25 + Qwen3 4B embeddings · protected RRF\n'
            fi
            if [[ "${effective_application_profile}" == ragi-application-v0.42 &&
                  -z "${selected_retrieval_profile}" &&
                  -r "${LIBRARY_ROOT}/state/use-local-reranker" ]] &&
               grep -qx 'on' "${LIBRARY_ROOT}/state/use-local-reranker"; then
                printf 'Reranker: requested (will verify the local service at startup)\n'
            else
                printf 'Reranker: disabled\n'
            fi
            ;;
        ragi-application-v0.3)
            printf 'Application: RAGI v0.3 (%s)\n' \
                "${effective_application_profile}"
            printf 'Semantic provider: Codex CLI · gpt-5.6-sol · medium\n'
            printf 'Claim extraction: authenticated source-span selection\n'
            printf 'Retrieval: BM25 + Qwen3 4B embeddings · protected RRF\n'
            printf 'Reranker: disabled\n'
            ;;
        ragi-application-v0.1-conversation.v1)
            printf 'Application: guarded conversational v1 (%s)\n' \
                "${effective_application_profile}"
            printf 'Semantic provider: Codex CLI · gpt-5.6-sol · medium\n'
            printf 'Retrieval: BM25 + Qwen3 4B embeddings · protected RRF\n'
            printf 'Reranker: disabled\n'
            ;;
        ragi-application-local-ollama-v1)
            printf 'Application: local-only Ollama v1 (%s)\n' \
                "${effective_application_profile}"
            printf 'Semantic provider: Ollama · qwen3.5:9b · local\n'
            printf 'Retrieval: BM25 paragraph search\n'
            printf 'Reranker: disabled\n'
            ;;
        "")
            printf 'Application: custom component configuration\n'
            [[ -n "${selected_semantic_profile}" ]] \
                && printf 'Semantic profile: %s\n' "${selected_semantic_profile}"
            [[ -n "${selected_retrieval_profile}" ]] \
                && printf 'Retrieval profile: %s\n' "${selected_retrieval_profile}"
            ;;
        *)
            printf 'Application: %s\n' "${effective_application_profile}"
            ;;
    esac
    printf 'Specialisation: %s\n' "${specialisation_summary}"
    printf 'Specialisation learning: %s\n' "${specialisation_learning_summary}"
    printf 'Library: %s\n' "${LIBRARY_ROOT}"

    if ${requires_embedding_model} || ${requires_ollama_semantic_model}; then
        check_ollama
    fi
    if ${requires_embedding_model}; then
        report_required_ollama_model "Ollama embeddings" "qwen3-embedding:4b-q8_0"
    fi
    if ${requires_ollama_semantic_model}; then
        report_required_ollama_model "Ollama semantics" "qwen3.5:9b"
    fi
    printf '\n'
}
for argument in "$@"; do
    if [[ "${argument}" == --retrieval-profile || "${argument}" == --retrieval-profile=* ]]; then
        use_default_retrieval=false
        break
    fi
done

process_command() {
    ps -p "$1" -o command= 2>/dev/null || true
}

process_is_running() {
    local state

    state="$(ps -p "$1" -o stat= 2>/dev/null || true)"
    [[ -n "${state//[[:space:]]/}" && "${state}" != *Z* ]]
}

is_owned_ragi_process() {
    local pid="$1"
    local observed_command
    local owned_command="${APP_ROOT}/.venv/bin/super-rag-ragi serve"

    observed_command="$(process_command "${pid}")"
    [[ "${observed_command}" == *"${owned_command}"* ]]
}

stop_owned_ragi_process() {
    local pid="$1"
    local attempt

    if ! is_owned_ragi_process "${pid}"; then
        return 0
    fi

    printf 'Stopping the existing RAGI instance (PID %s) on %s:%s...\n' \
        "${pid}" "${display_host}" "${display_port}"
    kill -TERM "${pid}" 2>/dev/null || true

    for attempt in {1..50}; do
        if ! process_is_running "${pid}"; then
            return 0
        fi
        sleep 0.1
    done

    if is_owned_ragi_process "${pid}"; then
        printf 'The existing RAGI instance did not stop cleanly; forcing it to close.\n' >&2
        kill -KILL "${pid}" 2>/dev/null || true
    fi

    for attempt in {1..20}; do
        if ! process_is_running "${pid}"; then
            return 0
        fi
        sleep 0.1
    done

    printf 'Could not stop the existing RAGI instance (PID %s).\n' "${pid}" >&2
    return 1
}

restart_owned_instance_if_needed() {
    local listener_pid
    local listener_pids

    if ! command -v lsof >/dev/null 2>&1; then
        printf 'Cannot check for an existing RAGI instance because lsof is unavailable.\n' >&2
        return 1
    fi

    listener_pids="$(lsof -nP -t -iTCP:"${display_port}" -sTCP:LISTEN 2>/dev/null || true)"

    while IFS= read -r listener_pid; do
        if [[ -z "${listener_pid}" ]]; then
            continue
        fi
        if [[ ! "${listener_pid}" =~ ^[0-9]+$ ]]; then
            printf 'Could not identify the process listening on %s:%s.\n' \
                "${display_host}" "${display_port}" >&2
            return 1
        fi
        if ! is_owned_ragi_process "${listener_pid}"; then
            printf '%s:%s is already in use by a process that is not owned by this RAGI checkout (PID %s).\n' \
                "${display_host}" "${display_port}" "${listener_pid}" >&2
            printf 'Stop that process or start RAGI with a different --port.\n' >&2
            return 1
        fi
    done <<< "${listener_pids}"

    while IFS= read -r listener_pid; do
        if [[ -z "${listener_pid}" ]]; then
            continue
        fi
        stop_owned_ragi_process "${listener_pid}"
    done <<< "${listener_pids}"
}

restart_owned_instance_if_needed

print_launch_summary
printf 'Starting RAGI with the library in %s\n' "${LIBRARY_ROOT}"
printf 'Open http://%s:%s in your browser.\n' "${display_host}" "${display_port}"

command=(.venv/bin/super-rag-ragi serve)
if [[ -z "$explicit_root" ]]; then
    command+=(--root "$LIBRARY_ROOT")
fi
if ${use_configured_saved_body_root} && [[ -n "${RAGI_SAVED_BODY_ROOT:-}" ]]; then
    command+=(--saved-body-root "${RAGI_SAVED_BODY_ROOT}")
fi
if ${use_default_application}; then
    command+=("${application_args[@]}")
elif ! ${application_was_explicit} && ${use_default_retrieval}; then
    command+=("${retrieval_args[@]}")
fi
if ${use_default_codex_client_admission}; then
    command+=("${codex_client_admission_args[@]}")
fi
if [[ ${#evidence_lane_args[@]} -gt 0 ]]; then
    command+=("${evidence_lane_args[@]}")
fi
if (( ${#pdf_args[@]} )); then
    command+=("${pdf_args[@]}")
fi
command+=("$@")
exec "${command[@]}"
