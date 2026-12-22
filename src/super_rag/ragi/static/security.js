let tokenPromise = null;

const errorMessages = Object.freeze({
  reasoning_settings_invalid: "Check the model name, server address and key. Use an HTTPS base URL for a hosted server or a loopback address for a local server.",
  compatible_key_required: "Open Status & Settings → Reasoning model, enter this provider’s API key, then check and apply the model.",
  compatible_authentication_failed: "The server refused access. Check the API key and your access to this model.",
  compatible_endpoint_missing: "Check the model name and API base URL. Include the API version, if needed, and omit /chat/completions.",
  compatible_request_rejected: "The server rejected the request. Check the model, its context capacity and output format. If structured output is unsupported, try JSON instructed in prompt.",
  compatible_connection_failed: "Could not reach the compatible server. Check the host and port and confirm the server is running.",
  compatible_structured_check_failed: "The model did not return the required JSON for the test question. Check the output format or try a different model.",
  compatible_tls_error: "The server’s HTTPS connection could not be verified. Check the address and certificate.",
  compatible_model_missing: "The server did not identify its model. Choose an endpoint that reports the model used.",
  compatible_rate_limit: "The server has reached a usage limit. Check your quota and try again later.",
  compatible_invalid_response: "The server did not return a valid Chat Completions response.",
  compatible_incomplete_response: "The model stopped without a complete answer or requested a tool. RAGI cannot accept this response.",
  compatible_output_limit: "The model reached its output limit. No incomplete result was accepted.",
  compatible_context_limit: "The model rejected the request size. Choose a model with more context.",
  compatible_model_changed: "The server reported a different model. Check and apply the model again.",
  compatible_timeout: "The compatible server took too long to respond.",
  compatible_service_error: "The model server returned an error. Check its address and service status.",
  reasoning_model_change_busy: "Wait for queued and active work to finish, then apply the model again.",
  reasoning_settings_changed: "The active model changed in another window. Refresh Settings and check your selection again.",
  reasoning_check_required: "Check this model again before applying it; the earlier check expired.",
  ollama_service_unavailable: "Ollama is unavailable. Open Ollama on this computer, then check the model again.",
  ollama_context_capacity_exceeded: "The request does not fit this model’s configured context. Select a larger supported context or narrow the question.",
  ollama_context_not_supported: "This model does not support the selected context capacity. Choose a smaller context.",
  ollama_output_limit_reached: "The model reached its output limit before finishing. No incomplete result was accepted.",
  ollama_cloud_model_not_allowed: "Choose a downloaded local model. Cloud models cannot be used for local reasoning.",
  ollama_completion_required: "This model only supports embeddings. Choose a model that can generate answers.",
  csrf_invalid: "Your RAGI browser session expired. Refresh this tab and try again.",
  active_wiki_unavailable: "No active Wiki yet.",
  fresh_initialization_required: "Set up a clean body in Status & Settings before adding documents or asking questions.",
  knowledge_body_display_name_conflict: "That topic title is already in use. Choose a different title and save again.",
  knowledge_body_display_name_immutable: "A saved topic keeps its original title in this version of RAGI.",
  knowledge_body_inventory_too_large: "The file list for this version is too large to save. Your working Topic remains open. Save a smaller group of papers or divide the collection into separate Topics.",
  knowledge_body_lifecycle_conflict: "The topic changed or another operation is using it. Wait for preparation to finish, check the selected topic and try again. If needed, copy your title before refreshing.",
  knowledge_body_state_unavailable: "The active topic status could not be read. Other system checks are shown separately.",
  learned_retrieval_not_ready: "Local search models are still getting ready. Check Status & Settings, then try again.",
  topic_library_unavailable: "The topic library needs attention. Saved packages were not changed.",
  tested_pdf_tools_unavailable: "The RAGI-tested PDF tools are unavailable on this computer.",
  installed_pdf_tools_unavailable: "RAGI could not select the installed PDF tools. Check the current tool status.",
});

export function codexSignInMessage(message, signInAction = "Recheck sign-in") {
  if (message === "codex_sign_in_required") {
    return "Codex is signed out. Run codex login in Terminal, then choose " + signInAction + ".";
  }
  if (message === "codex_sign_in_unknown") {
    return "RAGI could not confirm your Codex sign-in. Run codex login status in Terminal. If needed, run codex login, then choose " + signInAction + ".";
  }
  return "";
}

export function userFacingErrorMessage(message) {
  const login = codexSignInMessage(message);
  if (login) return login;
  const raw = String(message || "Something went wrong.");
  if (errorMessages[raw]) return errorMessages[raw];
  if (!raw.includes("_")) return raw;
  const readable = raw.replaceAll("_", " ");
  return `${readable.charAt(0).toUpperCase()}${readable.slice(1)}.`;
}

export function csrfToken() {
  if (!tokenPromise) {
    tokenPromise = fetch("/api/v1/browser-session", {
      method: "GET",
      credentials: "same-origin",
      cache: "no-store"
    }).then(async response => {
      const payload = await response.json();
      if (!response.ok || !payload.csrf_token) {
        throw new Error(payload.code || "browser_session_failed");
      }
      return payload.csrf_token;
    }).catch(error => {
      tokenPromise = null;
      throw error;
    });
  }
  return tokenPromise;
}

export async function requestWithCsrf(send) {
  async function sendOnce() {
    const tokenRequest = csrfToken();
    const result = await send(await tokenRequest);
    const rejected = result.status === 403 && result.payload?.code === "csrf_invalid";
    if (rejected && tokenPromise === tokenRequest) tokenPromise = null;
    return {result, rejected};
  }
  const first = await sendOnce();
  // The server rejects this code before calling the handler. Keep the exact same request.
  return first.rejected ? (await sendOnce()).result : first.result;
}

export async function apiRequest(path, options = {}) {
  const selected = {...options, credentials: "same-origin"};
  const method = (selected.method || "GET").toUpperCase();
  const isMutation = ["POST", "PUT", "PATCH", "DELETE"].includes(method);
  const send = async token => {
    const requestStarted = performance.now();
    if (isMutation) {
      selected.headers = new Headers(selected.headers || {});
      selected.headers.set("X-CSRF-Token", token);
    }
    const response = await fetch(path, selected);
    const responseHeadersReceived = performance.now();
    const responseText = await response.text();
    const responseTextReceived = performance.now();
    const payload = response.status === 204 ? null : JSON.parse(responseText);
    const jsonParsed = performance.now();
    window.dispatchEvent(new CustomEvent("ragi:api-timing", {detail: {
      path: String(path),
      method,
      status: response.status,
      fetch_to_headers_ms: responseHeadersReceived - requestStarted,
      response_transfer_and_text_ms: responseTextReceived - responseHeadersReceived,
      json_parse_ms: jsonParsed - responseTextReceived,
      api_total_ms: jsonParsed - requestStarted,
      response_bytes: new TextEncoder().encode(responseText).length
    }}));
    return {ok: response.ok, status: response.status, payload};
  };
  const {ok, payload} = isMutation ? await requestWithCsrf(send) : await send();
  if (!ok) throw new Error(payload?.code || "ragi_request_failed");
  return payload;
}
