import {apiRequest, userFacingErrorMessage} from "/static/security.js?v=0.1.3";

const path = "/api/v1/chat/time-budgets";
const form = document.querySelector("#time-budget-settings");
const fields = form.querySelector("fieldset");
const inputs = [...fields.querySelectorAll("input")];
const save = form.querySelector('[type="submit"]');
const reset = form.querySelector("#reset-time-budgets");
const reload = form.querySelector("#reload-time-budgets");
const hint = form.querySelector("#time-budget-hint");
const feedback = form.querySelector('[role="status"]');
let previous = null;
let editing = false;
let saving = false;
let revision = 0;

function showValues(data) {
  previous = data.overrides;
  const fallback = data.profile_minutes;
  for (const input of inputs) {
    const {detail, effort} = input.dataset;
    input.value = previous[detail]?.[effort] ?? "";
    input.placeholder = fallback ?? "Auto";
  }
  hint.textContent = fallback == null
    ? "These settings apply when a reasoning model is enabled."
    : `An empty field uses the model profile’s allowance of ${fallback} minutes. Chat asks before a model call if its time limit exceeds the allowance left.`;
  editing = false;
  fields.disabled = false;
  save.disabled = true;
  reset.disabled = !inputs.some(input => input.value !== "");
  reload.hidden = true;
}

export async function refreshTimeBudgets() {
  if (saving || editing) return;
  const version = ++revision;
  try {
    const data = await apiRequest(path);
    if (version !== revision || editing) return;
    showValues(data);
    feedback.textContent = "";
  } catch (error) {
    if (version !== revision || editing) return;
    fields.disabled = true;
    feedback.textContent = error.message === "chat_time_budgets_unavailable"
      ? "RAGI could not read state/chat-time-budgets.json in this library. Check file access. If the file is damaged, move it aside to keep a copy and reload to use the profile defaults."
      : `Could not read time budgets. ${userFacingErrorMessage(error.message)}`;
    reload.hidden = false;
  }
}

form.addEventListener("input", () => {
  editing = true;
  save.disabled = false;
  reset.disabled = false;
  feedback.textContent = "";
});
reset.addEventListener("click", () => {
  for (const input of inputs) input.value = "";
  editing = true;
  save.disabled = false;
  reset.disabled = true;
  feedback.textContent = "Select Save time budgets to use the profile allowance for every option.";
});
reload.addEventListener("click", () => {
  editing = false;
  refreshTimeBudgets();
});
form.addEventListener("submit", async event => {
  event.preventDefault();
  if (!previous || saving || !form.reportValidity()) return;
  const overrides = {};
  for (const input of inputs) {
    if (input.value === "") continue;
    const {detail, effort} = input.dataset;
    (overrides[detail] ??= {})[effort] = input.valueAsNumber;
  }
  saving = true;
  fields.disabled = true;
  reload.hidden = true;
  try {
    const data = await apiRequest(path, {
      method: "PATCH", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({overrides, expected_overrides: previous}),
    });
    showValues(data);
    feedback.textContent = "Time budgets saved for new questions.";
  } catch (error) {
    fields.disabled = false;
    feedback.textContent = error.message === "time_budgets_changed"
      ? "Another window changed these budgets. Reload the saved values before editing again."
      : `Could not save time budgets. ${userFacingErrorMessage(error.message)}`;
    reload.hidden = false;
  } finally {
    saving = false;
  }
});
