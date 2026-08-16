#!/usr/bin/env bash
# cli.sh — Shell-based CLI agent using llama-cli
# Mirrors the behaviour of cli.py without any Python dependencies.
#
# Usage:
#   cli-agent [--model 1b|3b|8b|deepseek] [--remote user@host] <command> [options]
#
# Commands:
#   (no command)                         Interactive conversation session
#   --chat <message>                     One-shot chat
#   --summarise <text or file>           Summarise text or a file
#   --logs [/path/to/logfile]            Analyse a log file (default: /var/log/syslog)
#   --journalctl [unit] [--lines N] [--boot]  Analyse systemd journal
#   --readme                             Generate / update README.md
#   --remote user@host                   Fetch logs/journal from a remote host via SSH

set -euo pipefail

# ─── Colour helpers ────────────────────────────────────────────────────────────
RED='\033[0;31m'
YLW='\033[1;33m'
GRN='\033[0;32m'
CYN='\033[0;36m'
BLD='\033[1m'
RST='\033[0m'

# ─── Model registry ────────────────────────────────────────────────────────────
declare -A MODEL_LABELS=(
    ["1b"]="Llama-3.2-1B-Instruct (Q4_K_M)"
    ["3b"]="Llama-3.2-3B-Instruct (Q4_K_M)"
    ["8b"]="Meta-Llama-3.1-8B-Instruct (Q4_K_M)"
    ["deepseek"]="DeepSeek-R1-Distill-Llama-8B (Q4_K_M)"
)

declare -A MODEL_REPOS=(
    ["1b"]="bartowski/Llama-3.2-1B-Instruct-GGUF"
    ["3b"]="bartowski/Llama-3.2-3B-Instruct-GGUF"
    ["8b"]="bartowski/Meta-Llama-3.1-8B-Instruct-GGUF"
    ["deepseek"]="bartowski/DeepSeek-R1-Distill-Llama-8B-GGUF"
)

declare -A MODEL_FILES=(
    ["1b"]="Llama-3.2-1B-Instruct-Q4_K_M.gguf"
    ["3b"]="Llama-3.2-3B-Instruct-Q4_K_M.gguf"
    ["8b"]="Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
    ["deepseek"]="DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf"
)

DEFAULT_MODEL="3b"
MAX_CONTENT_CHARS=7000
MAX_LOG_LINES=300

# ─── Sanity check ──────────────────────────────────────────────────────────────
if ! command -v llama-cli &>/dev/null; then
    echo -e "${RED}❌  llama-cli not found in PATH. Please install llama.cpp.${RST}" >&2
    exit 1
fi

# ─── Argument parsing — strip --model anywhere in argv ────────────────────────
MODEL_KEY="$DEFAULT_MODEL"
REMOTE_HOST=""
REMAINING_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)
            shift
            if [[ $# -gt 0 ]] && [[ -n "${MODEL_REPOS[$1]+x}" ]]; then
                MODEL_KEY="$1"
            elif [[ $# -gt 0 ]]; then
                echo -e "${YLW}⚠️   Unknown model '$1'. Available: ${!MODEL_REPOS[*]}${RST}" >&2
                echo -e "${YLW}    Defaulting to '$DEFAULT_MODEL'.${RST}" >&2
            else
                echo -e "${YLW}⚠️   --model requires a value. Available: ${!MODEL_REPOS[*]}${RST}" >&2
            fi
            ;;
        --remote)
            shift
            if [[ $# -gt 0 ]]; then
                REMOTE_HOST="$1"
            else
                echo -e "${YLW}⚠️   --remote requires a value, e.g. --remote user@host${RST}" >&2
            fi
            ;;
        *)
            REMAINING_ARGS+=("$1")
            ;;
    esac
    shift
done

# Rebuild positional parameters from what's left after stripping --model
if [[ ${#REMAINING_ARGS[@]} -gt 0 ]]; then
    set -- "${REMAINING_ARGS[@]}"
else
    set --
fi

# ─── Resolved model values ─────────────────────────────────────────────────────
HF_REPO="${MODEL_REPOS[$MODEL_KEY]}"
HF_FILE="${MODEL_FILES[$MODEL_KEY]}"
MODEL_LABEL="${MODEL_LABELS[$MODEL_KEY]}"
ALL_MODELS="$(IFS='|'; echo "${!MODEL_REPOS[*]}")"

echo -e "${CYN}🤖 Model: ${BLD}${MODEL_LABEL}${RST}${CYN} (--model {${ALL_MODELS}} to change)${RST}"

# ─── Base llama-cli args shared by every invocation ───────────────────────────
# --hf-repo / --hf-file  → download from HuggingFace (uses local cache after first run)
# -c 4096                → context window
# --no-display-prompt    → don't echo the prompt back into stdout
# --no-show-timings      → suppress the built-in timing line (we print our own)
# --simple-io            → cleaner output, better for piping
LLAMA_COMMON=(
    --hf-repo "$HF_REPO"
    --hf-file "$HF_FILE"
    -c 4096
    --no-display-prompt
    --simple-io
)

# ─── Temp-file directory (cleaned up on exit) ─────────────────────────────────
CLI_TMPDIR=$(mktemp -d /tmp/cli-agent.XXXXXX)
trap 'rm -rf "$CLI_TMPDIR"' EXIT

# ─── Stderr noise filter ───────────────────────────────────────────────────────
# Filters llama.cpp load/init messages and the startup banner from stderr.
# Written as a function with separate -e flags to avoid quoting/backslash issues.
_filter_llama_noise() {
    # grep -vE returns exit 1 when every line is filtered out (no output).
    # The `|| true` prevents set -e from treating that as a script error.
    grep -vE \
        -e 'llama_model_load|llm_load_|llama_kv_cache|llama_new_context|ggml_' \
        -e 'system info:|sampler chain|perf_context|main: llama|main: chat' \
        -e 'build[[:space:]]*:|model[[:space:]]*:[[:space:]].*GGUF' \
        -e 'ftype[[:space:]]*:|modalities[[:space:]]*:' \
        -e '[Ll]oading model|using custom system|available commands' \
        -e '/exit|/regen|/clear|/read |/glob' \
        -e 'Exiting\.\.\.' \
        -e '\[ Prompt:' \
        || true
}

# ─── Helper: one-shot inference ───────────────────────────────────────────────
# infer <system_prompt> <user_prompt>
# Uses -no-cnv -st: plain generation (no peg-native grammar/emoji errors) with
# single-turn auto-exit. set +e/set -e brackets capture llama-cli's exit code
# safely (this build returns 1 on clean -st exit; we normalise that to 0).
# -sysf supplies the system prompt from a file (avoids ARG_MAX on large prompts).
infer() {
    local sys_prompt="$1"
    local user_prompt="$2"

    local sys_file="${CLI_TMPDIR}/sys.txt"
    local usr_file="${CLI_TMPDIR}/usr.txt"
    local err_file="${CLI_TMPDIR}/stderr.txt"
    printf '%s' "$sys_prompt" > "$sys_file"
    printf '%s' "$user_prompt" > "$usr_file"

    local t_start
    t_start=$(date +%s%N)

    # -no-cnv  → plain generation: no conversation grammar, no peg-native emoji errors.
    # -st      → single-turn: exit immediately after generating the response.
    # -f       → user prompt from file (handles special chars / large payloads safely).
    # -sysf    → system prompt from file.
    # Stderr goes to a temp file (no background subshell / pipe-open hang).
    # set +e / set -e brackets let us capture the exit code safely: this build
    # returns 1 on a normal clean -st exit, which we normalise to 0 below.
    local exit_code=0
    set +e
    llama-cli "${LLAMA_COMMON[@]}" \
        -sysf "$sys_file" \
        -f    "$usr_file" \
        -no-cnv -st \
        2>"$err_file"
    exit_code=$?
    set -e
    # Treat exit code 1 as success (normal clean exit for this llama-cli build).
    if [[ $exit_code -eq 1 ]]; then exit_code=0; fi

    # Filter and re-emit the captured stderr now that llama-cli has exited.
    _filter_llama_noise < "$err_file" >&2

    local t_end
    t_end=$(date +%s%N)
    local elapsed_ms=$(( (t_end - t_start) / 1000000 ))
    printf "\n${CYN}⏱  %.1fs${RST}\n" "$(echo "scale=1; $elapsed_ms/1000" | bc)" >&2
    return $exit_code
}

# ─── Helper: truncate text to MAX_CONTENT_CHARS, keeping the tail ─────────────
# Prints (possibly truncated) text and returns 1 if truncated, 0 if not.
truncate_content() {
    local text="$1"
    local max="${2:-$MAX_CONTENT_CHARS}"
    if [[ ${#text} -le $max ]]; then
        printf '%s' "$text"
        return 0
    fi
    local tail="${text: -$max}"
    # Trim any partial first line
    printf '%s' "${tail#*$'\n'}"
    return 1
}

# ─── Helper: list project files (for context) ─────────────────────────────────
project_file_listing() {
    find . \
        -not -path '*/.venv/*' \
        -not -path '*/.git/*' \
        -type f | sort | head -100
}

# ─── Helper: gather key project config files ──────────────────────────────────
gather_project_context() {
    local ctx=""
    local priority_files=(
        pyproject.toml setup.py setup.cfg
        requirements.txt requirements-dev.txt
        Makefile setup.sh
    )
    for f in "${priority_files[@]}"; do
        if [[ -f "$f" ]]; then
            ctx+="=== $f ===\n$(head -c 2000 "$f")\n\n"
        fi
    done
    # First 4 Python source files, first 60 lines each
    local count=0
    while IFS= read -r py && [[ $count -lt 4 ]]; do
        ctx+="=== $py (first 60 lines) ===\n$(head -n 60 "$py")\n\n"
        (( count++ )) || true
    done < <(find . -not -path '*/.venv/*' -not -path '*/.git/*' -name '*.py' | sort | head -4)
    printf '%b' "$ctx"
}

# ─── Helper: extract ```markdown block from AI response ───────────────────────
extract_markdown() {
    local response="$1"
    # Prefer an explicit ```markdown fence
    if printf '%s' "$response" | grep -q '^```markdown$'; then
        printf '%s' "$response" \
            | awk '/^```markdown$/{found=1; next} found && /^```$/{exit} found{print}'
        return
    fi
    # Fallback: any fenced block whose first content line looks like markdown
    printf '%s' "$response" \
        | awk '
            /^```/{
                in_block = !in_block
                if (!in_block && found) exit
                next
            }
            in_block && !found && /^(#{1,6} |\*|-|[0-9]+\.)/ { found=1 }
            in_block && found { print }
        '
}

# ─── Helper: extract and run ```bash blocks from an AI response ───────────────
# exec_bash_blocks <response_text>
# Finds every ```bash...``` fence, prints the command, runs it, shows output.
exec_bash_blocks() {
    local response="$1"
    local cmd
    local found_any=false

    while IFS= read -r cmd; do
        [[ -z "${cmd// }" ]] && continue
        found_any=true
        echo ""
        echo -e "${CYN}▶ Executing:${RST} ${BLD}${cmd}${RST}"
        # Run in a subshell so a failing command doesn't abort the script
        ( eval "$cmd" ) || true
    done < <(printf '%s' "$response" \
        | sed 's/\(.*[^`]\)```/\1\n```/g' \
        | awk '/^```bash$/{p=1;next} /^```$/ && p{p=0;next} p{print}')

    [[ "$found_any" == true ]] && echo ""
}

# ─── Build the interactive system prompt with live directory listing ────────────
DIR_INFO="Project file listing (excluding .venv and .git):
$(project_file_listing)"

INTERACTIVE_SYS="You are a helpful terminal assistant. Answer user questions directly and concisely. \
When you need to run a shell command, wrap it in \`\`\`bash code blocks — they will be executed automatically. \
Do NOT suggest or mention README commands unless the user explicitly asks about README or documentation.

${DIR_INFO}"

# ═══════════════════════════════════════════════════════════════════════════════
# Subcommand dispatch
# ═══════════════════════════════════════════════════════════════════════════════
CMD="${1:-}"

case "$CMD" in

# ── --chat ─────────────────────────────────────────────────────────────────────
--chat)
    if [[ $# -lt 2 ]]; then
        echo -e "${YLW}⚠️   Please provide a message. Usage: cli-agent --chat <message>${RST}" >&2
        exit 1
    fi
    shift
    USER_MSG="$*"
    # Capture response so we can both print it and auto-run any ```bash blocks
    RESPONSE=$(infer "$INTERACTIVE_SYS" "$USER_MSG")
    echo "$RESPONSE"
    exec_bash_blocks "$RESPONSE"
    ;;

# ── --summarise ────────────────────────────────────────────────────────────────
--summarise)
    SYS_SUMM="You are a helpful assistant. Summarise content clearly and concisely."
    shift || true

    if [[ $# -gt 0 ]]; then
        RAW_INPUT="$*"
    elif [[ ! -t 0 ]]; then
        RAW_INPUT=$(cat)
    else
        echo -e "${YLW}⚠️   Please provide text or a file path to summarise.${RST}" >&2
        echo    "Usage: cli-agent --summarise <text or file>" >&2
        echo    "       echo 'some text' | cli-agent --summarise" >&2
        exit 1
    fi

    if [[ -f "$RAW_INPUT" ]]; then
        echo "--- Summarising file: $RAW_INPUT ---"
        CONTENT=$(cat "$RAW_INPUT")
    else
        echo "--- Summarising provided text ---"
        CONTENT="$RAW_INPUT"
    fi

    if [[ ${#CONTENT} -gt $MAX_CONTENT_CHARS ]]; then
        echo -e "${YLW}⚠️   Input was very large; summarising the final portion only.${RST}"
        CONTENT="${CONTENT: -$MAX_CONTENT_CHARS}"
        CONTENT="${CONTENT#*$'\n'}"
    fi

    PROMPT="Summarise the following content concisely. Use clear bullet points highlighting the key points, main ideas, and any important details. Keep the summary brief but complete.

${CONTENT}"

    echo ""
    infer "$SYS_SUMM" "$PROMPT"
    ;;

# ── --logs ─────────────────────────────────────────────────────────────────────
--logs)
    SYS_LOGS="You are a Linux system expert. Analyse log files and provide clear, actionable insights."
    shift || true  # consume '--logs'

    # Parse --logs sub-options: [logfile] [--lines N]
    LOG_FILE="/var/log/syslog"
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --lines)
                if [[ $# -gt 1 ]] && [[ "$2" =~ ^[0-9]+$ ]]; then
                    MAX_LOG_LINES="$2"; shift
                fi
                shift ;;
            *)
                LOG_FILE="$1"; shift ;;
        esac
    done

    if [[ -n "$REMOTE_HOST" ]]; then
        echo "--- Analysing log file on ${REMOTE_HOST}: ${LOG_FILE} ---"
        if ! CONTENT=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE_HOST" \
                "tail -n ${MAX_LOG_LINES} ${LOG_FILE}" 2>&1); then
            echo -e "${RED}⚠️   SSH error fetching ${LOG_FILE} from ${REMOTE_HOST}:${RST}" >&2
            echo    "$CONTENT" >&2
            exit 1
        fi
        TOTAL_LINES=$(printf '%s' "$CONTENT" | wc -l)
    else
        if [[ ! -e "$LOG_FILE" ]]; then
            echo -e "${RED}⚠️   Log file not found: $LOG_FILE${RST}" >&2
            echo    "Usage: cli-agent --logs [/path/to/logfile]" >&2
            exit 1
        fi

        if [[ ! -r "$LOG_FILE" ]]; then
            echo -e "${RED}⚠️   Permission denied reading $LOG_FILE.${RST}" >&2
            echo    "Try: sudo cli-agent --logs $LOG_FILE" >&2
            exit 1
        fi

        echo "--- Analysing log file: $LOG_FILE ---"
        TOTAL_LINES=$(wc -l < "$LOG_FILE")
        CONTENT=$(tail -n "$MAX_LOG_LINES" "$LOG_FILE")
    fi

    if [[ ${#CONTENT} -gt $MAX_CONTENT_CHARS ]]; then
        CONTENT="${CONTENT: -$MAX_CONTENT_CHARS}"
        CONTENT="${CONTENT#*$'\n'}"
        SHOWN=$(printf '%s' "$CONTENT" | wc -l)
        echo -e "📋 File has ${TOTAL_LINES} lines total; analysing the most recent ~${SHOWN} lines."
    elif [[ $TOTAL_LINES -gt $MAX_LOG_LINES ]]; then
        SHOWN=$(printf '%s' "$CONTENT" | wc -l)
        echo -e "📋 File has ${TOTAL_LINES} lines total; analysing the most recent ~${SHOWN} lines."
    fi

    LOG_SOURCE="${REMOTE_HOST:+${REMOTE_HOST}:}${LOG_FILE}"
    PROMPT="Analyse the following log file excerpt from '${LOG_SOURCE}' and provide clear insights.
Structure your response with these sections:
🔴 ERRORS & CRITICAL ISSUES — list any error or critical log entries
⚠️  WARNINGS — notable warnings that may need attention
📊 ACTIVITY SUMMARY — what the system was doing (services, processes, events)
💡 RECOMMENDATIONS — any actions worth taking based on what you see

Log excerpt:
${CONTENT}"

    echo ""
    infer "$SYS_LOGS" "$PROMPT"
    ;;

# ── --journalctl ───────────────────────────────────────────────────────────────
--journalctl)
    SYS_JCTL="You are a Linux system expert. Analyse systemd journal output and provide clear, actionable insights."
    shift || true

    UNIT=""
    N_LINES=200
    BOOT_ONLY=false
    ERRORS_ONLY=false

    while [[ $# -gt 0 ]]; do
        case "$1" in
            --lines)
                if [[ $# -gt 1 ]] && [[ "$2" =~ ^[0-9]+$ ]]; then
                    N_LINES="$2"; shift
                fi
                shift ;;
            --boot)
                BOOT_ONLY=true; shift ;;
            --errors)
                ERRORS_ONLY=true; shift ;;
            *)
                UNIT="$1"; shift ;;
        esac
    done

    JCTL_CMD=(journalctl --no-pager -n "$N_LINES" --output=short-precise)
    [[ "$BOOT_ONLY"   == true ]] && JCTL_CMD+=(-b)
    [[ "$ERRORS_ONLY" == true ]] && JCTL_CMD+=(-p err)   # syslog priority ≤3 (emerg/alert/crit/err)
    [[ -n "$UNIT" ]]             && JCTL_CMD+=(-u "$UNIT")

    UNIT_LABEL="${UNIT:-system journal}"
    REMOTE_LABEL="${REMOTE_HOST:+${REMOTE_HOST}: }"
    if [[ "$ERRORS_ONLY" == true ]]; then
        echo "--- Querying journalctl on ${REMOTE_LABEL}${UNIT_LABEL} — errors only (priority ≤3, last ${N_LINES} entries) ---"
    else
        echo "--- Querying journalctl on ${REMOTE_LABEL}${UNIT_LABEL} (last ${N_LINES} lines) ---"
    fi

    if [[ -n "$REMOTE_HOST" ]]; then
        # Build the remote command as a single quoted string
        REMOTE_CMD="${JCTL_CMD[*]}"
        if ! JOURNAL_OUTPUT=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE_HOST" "$REMOTE_CMD" 2>&1); then
            echo -e "${RED}⚠️   SSH/journalctl error on ${REMOTE_HOST}: ${JOURNAL_OUTPUT}${RST}" >&2
            exit 1
        fi
    else
        if ! command -v journalctl &>/dev/null; then
            echo -e "${RED}⚠️   journalctl not found. This requires a systemd-based system.${RST}" >&2
            exit 1
        fi
        if ! JOURNAL_OUTPUT=$("${JCTL_CMD[@]}" 2>&1); then
            echo -e "${RED}⚠️   journalctl error: ${JOURNAL_OUTPUT}${RST}" >&2
            exit 1
        fi
    fi

    if [[ -z "${JOURNAL_OUTPUT// }" ]]; then
        if [[ "$ERRORS_ONLY" == true ]]; then
            echo "✅  No errors found in: ${UNIT_LABEL}"
        else
            echo "ℹ️   No journal entries found for: ${UNIT_LABEL}"
        fi
        exit 0
    fi

    if [[ ${#JOURNAL_OUTPUT} -gt $MAX_CONTENT_CHARS ]]; then
        JOURNAL_OUTPUT="${JOURNAL_OUTPUT: -$MAX_CONTENT_CHARS}"
        JOURNAL_OUTPUT="${JOURNAL_OUTPUT#*$'\n'}"
        SHOWN=$(printf '%s' "$JOURNAL_OUTPUT" | wc -l)
        echo -e "📋 Output was large; analysing the most recent ~${SHOWN} lines."
    fi

    if [[ "$ERRORS_ONLY" == true ]]; then
        PROMPT="Analyse the following error-level journal entries for '${UNIT_LABEL}'.
These are filtered to priority ≤3 (emerg/alert/crit/err) only.
Structure your response with these sections:
🔴 ERROR DETAILS — describe each error entry, what it means, and likely cause
💡 ROOT CAUSE ANALYSIS — what is most likely causing these errors
🛠  REMEDIATION STEPS — concrete commands or actions to fix the issues

Journal errors:
${JOURNAL_OUTPUT}"
    else
        PROMPT="Analyse the following systemd journal output for '${UNIT_LABEL}' and provide clear insights.
Structure your response with these sections:
🔴 ERRORS & CRITICAL ISSUES — list any error or failed entries
⚠️  WARNINGS — notable warnings that may need attention
📊 ACTIVITY SUMMARY — what the service/system was doing
💡 RECOMMENDATIONS — any actions worth taking based on what you see

Journal output:
${JOURNAL_OUTPUT}"
    fi

    echo ""
    infer "$SYS_JCTL" "$PROMPT"
    ;;

# ── --readme ───────────────────────────────────────────────────────────────────
--readme)
    SYS_README="You are a technical writer. Write clear, accurate, and well-structured README documentation for software projects."
    README_PATH="README.md"

    if [[ ! -f "$README_PATH" ]]; then
        echo -e "${YLW}⚠️   README.md not found. Creating a blank one…${RST}"
        printf '# Project Name\n\nProject description goes here.\n' > "$README_PATH"
        echo -e "${GRN}✅ Created empty README.md${RST}"
    fi

    README_CONTENT=$(cat "$README_PATH")
    echo "--- Current README.md ---"
    echo "$README_CONTENT"
    echo "--- End of README.md ---"
    echo ""

    PROJECT_CONTEXT=$(gather_project_context)

    PROMPT="Here is the current README.md:

${README_CONTENT}

Key project files for context:

${PROJECT_CONTEXT}

Rewrite the README.md completely so it accurately describes this project. \
Include: project name, description, features, installation steps, usage examples, \
available CLI commands, dependencies, and any other relevant sections. \
Output ONLY the finished README content inside a single \`\`\`markdown code block. \
Do not add any commentary outside the code block."

    echo -e "⏳ Generating new README…"
    RESPONSE=$(infer "$SYS_README" "$PROMPT")
    echo "$RESPONSE"

    NEW_README=$(extract_markdown "$RESPONSE")
    if [[ -n "$NEW_README" ]]; then
        printf '%s\n' "$NEW_README" > "$README_PATH"
        echo ""
        echo -e "${GRN}✅ README.md has been updated!${RST}"
        echo -e "📝 Wrote ${#NEW_README} characters to README.md"
    else
        echo ""
        echo -e "${YLW}⚠️   No markdown block found in response. README not updated.${RST}"
        echo    "🔍 Raw response length: ${#RESPONSE} characters"
    fi
    ;;

# ── Interactive conversation mode ──────────────────────────────────────────────
"")
    echo -e "${BLD}--- AI Shell Assistant (llama-cli conversation mode) ---${RST}"
    echo    "--- Ctrl+C to quit ---"
    echo    "--- For one-shot commands, use CLI flags instead:     ---"
    echo    "---   cli-agent --chat <msg>                          ---"
    echo    "---   cli-agent --summarise <file>                    ---"
    echo    "---   cli-agent --logs [file]                         ---"
    echo    "---   cli-agent --journalctl [unit] [--lines N]       ---"
    echo    "---   cli-agent --readme                              ---"
    echo    ""
    echo -e "$DIR_INFO"
    echo    ""

    # -cnv  → interactive conversation / REPL loop with full history
    # System prompt to file (directory listing can be large)
    local sys_file="${CLI_TMPDIR}/sys.txt"
    printf '%s' "$INTERACTIVE_SYS" > "$sys_file"

    exec llama-cli "${LLAMA_COMMON[@]}" \
        -sysf "$sys_file" \
        -cnv \
        2> >(_filter_llama_noise >&2)
    ;;

# ── Unknown argument ───────────────────────────────────────────────────────────
*)
    echo -e "${RED}⚠️   Unknown argument: $CMD${RST}" >&2
    echo "" >&2
    echo "Usage: cli-agent [--model ${ALL_MODELS}] [--remote user@host] <command> [options]" >&2
    echo "" >&2
    echo "Commands:" >&2
    echo "  (no command)                              Interactive conversation session" >&2
    echo "  --chat <message>                          One-shot chat" >&2
    echo "  --summarise <text or file>                Summarise text or file" >&2
    echo "  --logs [/path/to/logfile]                 Analyse log file (default: /var/log/syslog)" >&2
    echo "  --journalctl [unit] [--lines N] [--boot]  Analyse systemd journal" >&2
    echo "  --readme                                  Generate / update README.md" >&2
    echo "" >&2
    echo "Remote options:" >&2
    echo "  --remote user@host                        Fetch logs/journal from a remote host via SSH" >&2
    echo "  (works with --logs and --journalctl; SSH key auth recommended)" >&2
    exit 1
    ;;

esac
