// Shoply – frontend.
// The backend connection is added step by step. So far: GET /health, POST /classify,
// POST /review and GET /cases (saved tickets are loaded when the page opens).

// Local preview can override the API address. The live site uses its gateway.
const localHost = ["localhost", "127.0.0.1"].includes(window.location.hostname);
const API_BASE_URL = window.APP_CONFIG?.apiBaseUrl ||
  (localHost ? "http://127.0.0.1:8001" : "/api");

const MIN_MESSAGE_LENGTH = 1;

// Backend status values and how we show them.
const STATUS_HUMAN_REVIEW = "human_review";
const STATUS_LABELS = {
  classified: "Classified",
  human_review: "Needs review",
  reviewed: "Manually reviewed",
};

// Name sent to the backend as the reviewer (fixed for now).
const REVIEWER_NAME = "support-agent";

// Exact Bitext category values accepted by the review API.
const CATEGORIES = [
  "ACCOUNT", "ORDER", "INVOICE", "CONTACT", "PAYMENT",
  "FEEDBACK", "REFUND", "DELIVERY", "SHIPPING",
];

// Development helper: one example ticket per backend category, for the buttons under the form.
const EXAMPLE_TICKETS = [
  { label: "ACCOUNT", text: "I cannot sign in to my account because I forgot my password." },
  { label: "ORDER", text: "I placed an order yesterday and would like to cancel it." },
  { label: "INVOICE", text: "Could you send me the invoice for my recent purchase?" },
  { label: "CONTACT", text: "How can I contact a customer service representative?" },
  { label: "PAYMENT", text: "My card payment was declined, but the amount was deducted." },
  { label: "FEEDBACK", text: "I would like to share feedback about my shopping experience." },
  { label: "REFUND", text: "I returned the damaged product and would like to know when my refund will arrive." },
  { label: "DELIVERY", text: "My order was due to arrive yesterday, but I have not received it." },
  { label: "SHIPPING", text: "Has my order been shipped, and can I get a tracking number?" },
];

const state = {
  classified: [],
  review: [],
};

const form = document.getElementById("ticket-form");
const messageInput = document.getElementById("ticket-message");
const errorEl = document.getElementById("form-error");
const successEl = document.getElementById("form-success");
const successDetail = document.getElementById("success-detail");
const classifiedList = document.getElementById("classified-list");
const reviewList = document.getElementById("review-list");
const backendStatus = document.getElementById("backend-status");

const evaluationLink = document.getElementById("evaluation-monitoring-link");
// Use the local evaluation service on loopback; deployed sites use their gateway.
const evaluationUrl = window.APP_CONFIG?.evaluationUrl ??
  (localHost ? "http://127.0.0.1:8501" : "/evaluation/");
if (evaluationUrl) {
  try {
    const url = new URL(evaluationUrl, window.location.href);
    if (url.protocol === "http:" || url.protocol === "https:") {
      evaluationLink.href = url.href;
      evaluationLink.hidden = false;
    }
  } catch {
    // Leave the link hidden when the dashboard address is invalid.
  }
}
const submitButton = form.querySelector("button[type=submit]");
const submitLabel = submitButton.textContent;

// --- Backend API ----------------------------------------------------------

// One place for all backend requests. Returns the JSON answer, or throws an
// Error with a short message that is safe to show to the user.
async function apiRequest(path, options = {}) {
  let response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      headers: options.body ? { "Content-Type": "application/json" } : {},
      ...options,
    });
  } catch {
    throw new Error("Backend not reachable. Please try again later.");
  }

  let data = null;
  try {
    data = await response.json();
  } catch {
    // The answer had no JSON body.
  }

  if (!response.ok) {
    // The backend sends errors as { error: { code, message } }.
    throw new Error(data?.error?.message ?? `Request failed (${response.status}).`);
  }
  return data;
}

// GET /health: shows in the dashboard header whether the backend is available.
async function checkBackendHealth() {
  try {
    await apiRequest("/health");
    setBackendStatus("online", "Backend online");
  } catch {
    setBackendStatus("offline", "Backend offline");
  }
}

function setBackendStatus(state, text) {
  backendStatus.dataset.state = state;
  backendStatus.textContent = text;
}

// --- Ticket submission --------------------------------------------------

// POST /classify: sends the ticket text to the backend. The backend creates the
// ticket id and answers with category, confidence (0-1) and status.
async function submitTicket(message) {
  const result = await apiRequest("/classify", {
    method: "POST",
    // Server applies the persisted Classification-only primary/fallback sequence.
    body: JSON.stringify({text: message}),
  });
  return toTicket(result);
}

// Turns a ticket from the backend into the shape the dashboard uses.
function toTicket(result) {
  return {
    id: result.ticket_id,
    message: result.text,
    category: result.category,
    confidence: Number.isFinite(result.confidence) ? Math.round(result.confidence * 100) : null,
    status: result.status,
    reviewReason: result.review_reason ?? null,
    modelVersion: typeof result.model_version === "string" ? result.model_version : null,
    customerReply: result.customer_reply, // may be null when no model produced a suggestion
  };
}

// GET /cases: loads all saved tickets (newest first) and sorts them into the
// two dashboard lists by status.
async function loadTickets() {
  const cases = await apiRequest("/cases");
  const tickets = cases.map(toTicket);
  state.review = tickets.filter((ticket) => ticket.status === STATUS_HUMAN_REVIEW);
  state.classified = tickets.filter((ticket) => ticket.status !== STATUS_HUMAN_REVIEW);
}

// POST /review: a human confirms ("approve") or changes ("correct") the category.
// A correction needs the new category and the reply text for the customer.
async function sendReview(ticket, newCategory, writtenReply = null) {
  const body = {
    ticket_id: ticket.id,
    decision: newCategory ? "correct" : "approve",
    reviewer: REVIEWER_NAME,
  };
  if (newCategory) {
    body.final_category = newCategory;
    body.customer_reply = writtenReply ?? ticket.customerReply;
  }
  await apiRequest("/review", { method: "POST", body: JSON.stringify(body) });
}

// --- Rendering ------------------------------------------------------------

// Small chip like "Category: Account". Without a value it shows a dashed placeholder.
function createChip(label, value) {
  const chip = document.createElement("span");
  chip.className = value == null ? "chip chip-empty" : "chip";
  chip.textContent = `${label}: ${value ?? "–"}`;
  return chip;
}

// Resolve the exact backend model identifier to a short, human-readable label.
// Never infer the model from the current Settings selection: tickets can use fallbacks.
const MODEL_LABELS = Object.freeze({
  "local:mlx-community/Qwen3-4B-Instruct-2507-4bit": "Qwen3 4B",
  "local:mlx-community/gemma-3-text-4b-it-4bit": "Gemma 3 4B",
  "local:mlx-community/Phi-4-mini-instruct-4bit": "Phi-4 Mini",
  "local:mlx-community/Llama-3.2-3B-Instruct-4bit": "Llama 3.2 3B",
  "openai:gpt-4.1-mini": "GPT-4.1 mini",
  "openai:gpt-4.1": "GPT-4.1",
  "gemini:gemini-3.5-flash-lite": "Gemini 3.5 Flash-Lite",
  "gemini:gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite",
});
function formatModelName(modelVersion) {
  if (typeof modelVersion !== "string" || !modelVersion.trim()) return null;
  return MODEL_LABELS[modelVersion] || modelVersion;
}

function createTicketCard(ticket) {
  const card = document.createElement("li");
  card.className = "ticket";

  const head = document.createElement("div");
  head.className = "ticket-head";

  const id = document.createElement("span");
  id.className = "ticket-id";
  id.textContent = ticket.id;

  const badge = document.createElement("span");
  badge.className = ticket.status === STATUS_HUMAN_REVIEW ? "badge badge-review" : "badge badge-pending";
  badge.textContent = STATUS_LABELS[ticket.status] ?? ticket.status;

  const category = createChip("Category", ticket.category);
  const confidence = createChip("Confidence", ticket.confidence == null ? null : `${ticket.confidence}%`);
  const model = createChip("Model", formatModelName(ticket.modelVersion));
  model.classList.add("chip-model");
  model.title = ticket.modelVersion || "Model not recorded";

  // All ticket states, including Human Review, show the model that actually classified it.
  const chips = document.createElement("div");
  chips.className = "ticket-chips";
  chips.append(category, confidence, model, badge);
  if (ticket.reviewReason === "all_models_unavailable") {
    chips.append(createChip("Reason", "All models unavailable"));
  }

  head.append(id, chips);

  // textContent (not innerHTML) so user input is never run as HTML.
  const message = document.createElement("p");
  message.className = "ticket-message";
  message.textContent = ticket.message;

  card.append(head, message);

  // Only tickets waiting for a human get the review buttons.
  if (ticket.status === STATUS_HUMAN_REVIEW) {
    card.append(createReviewActions(ticket));
  }

  return card;
}

// Approve = category is right. Correct = category is wrong: a dropdown opens and
// choosing a category sends the correction.
function createReviewActions(ticket) {
  const actions = document.createElement("div");
  actions.className = "review-actions";
  const noModelPrediction = ticket.category == null;

  const approve = document.createElement("button");
  approve.type = "button";
  approve.className = "review-btn";
  approve.textContent = "Approve";
  // No classification was generated; nothing exists for a human to approve.
  approve.hidden = noModelPrediction;

  const correct = document.createElement("button");
  correct.type = "button";
  correct.className = "review-btn review-btn-secondary";
  correct.textContent = noModelPrediction ? "Classify manually" : "Correct";

  const select = document.createElement("select");
  select.className = "review-select";
  select.setAttribute("aria-label", "Choose the correct category");
  select.append(new Option("Choose category…", ""));
  CATEGORIES.forEach((name) => select.append(new Option(name, name)));
  select.hidden = true;

  const replyInput = document.createElement("textarea");
  replyInput.className = "review-reply";
  replyInput.setAttribute("aria-label", "Write the customer reply");
  replyInput.placeholder = "Write a customer reply before saving";
  replyInput.rows = 2;
  replyInput.hidden = true;

  const save = document.createElement("button");
  save.type = "button";
  save.className = "review-btn";
  save.textContent = "Save review";
  save.hidden = true;

  const error = document.createElement("p");
  error.className = "ticket-error";
  error.hidden = true;

  const controls = [approve, correct, select, replyInput, save];
  approve.addEventListener("click", () => handleReview(ticket, null, controls, error));
  correct.addEventListener("click", () => {
    correct.hidden = true;
    select.hidden = false;
    if (noModelPrediction) {
      replyInput.hidden = false;
      save.hidden = false;
    }
    select.focus();
  });
  // Existing predictions can still use the original one-click correction path.
  select.addEventListener("change", () => {
    if (!noModelPrediction && select.value !== "") {
      handleReview(ticket, select.value, controls, error);
    }
  });
  save.addEventListener("click", () => {
    if (!select.value || !replyInput.value.trim()) {
      error.textContent = "Choose a category and write the customer reply.";
      error.hidden = false;
      return;
    }
    handleReview(ticket, select.value, controls, error, replyInput.value.trim());
  });

  actions.append(approve, correct, select, replyInput, save, error);
  return actions;
}

// Sends the review. newCategory is null for "approve".
async function handleReview(ticket, newCategory, controls, errorEl, writtenReply = null) {
  errorEl.hidden = true;
  controls.forEach((control) => (control.disabled = true));

  try {
    await sendReview(ticket, newCategory, writtenReply);

    // Reviewed: load the tickets again, so the dashboard shows what is saved in the backend.
    await reloadTickets();
  } catch (error) {
    errorEl.textContent = error.message;
    errorEl.hidden = false;
    controls.forEach((control) => (control.disabled = false));
    controls[2].value = ""; // so the same category can be chosen again
  }
}

function renderList(listEl, tickets, emptyText, isError = false) {
  listEl.replaceChildren();

  if (tickets.length === 0) {
    const empty = document.createElement("li");
    empty.className = isError ? "ticket-empty ticket-empty-error" : "ticket-empty";
    empty.textContent = emptyText;
    listEl.append(empty);
    return;
  }

  tickets.forEach((ticket) => listEl.append(createTicketCard(ticket)));
}

function renderDashboard() {
  document.getElementById("classified-count").textContent = state.classified.length;
  document.getElementById("review-count").textContent = state.review.length;
  renderList(classifiedList, state.classified, "No tickets yet. New tickets will show up here.");
  renderList(reviewList, state.review, "No tickets need review.");
}

// --- Form handling --------------------------------------------------------

function showError(text) {
  errorEl.textContent = text;
  errorEl.hidden = false;
  successEl.hidden = true;
  messageInput.setAttribute("aria-invalid", "true");
}

function clearError() {
  errorEl.hidden = true;
  messageInput.removeAttribute("aria-invalid");
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const message = messageInput.value.trim();

  if (message.length === 0) {
    showError("Please describe your issue before submitting.");
    return;
  }
  if (message.length < MIN_MESSAGE_LENGTH) {
    showError(`Please write at least ${MIN_MESSAGE_LENGTH} characters.`);
    return;
  }

  clearError();
  successEl.hidden = true;

  // Loading state: the button is blocked until the backend has answered.
  submitButton.disabled = true;
  submitButton.textContent = "Sending…";

  try {
    const ticket = await submitTicket(message);

    // Load the tickets again: the backend decides where the new ticket belongs.
    await reloadTickets();

    form.reset();
    successDetail.textContent = `Ticket ${ticket.id}`;
    successEl.hidden = false;
  } catch (error) {
    showError(error.message);
  } finally {
    submitButton.disabled = false;
    submitButton.textContent = submitLabel;
  }
});

messageInput.addEventListener("input", () => {
  if (!errorEl.hidden) clearError();
});

// Example buttons: put the example text into the field, the user sends it.
const exampleButtons = document.getElementById("example-buttons");
EXAMPLE_TICKETS.forEach((example) => {
  const button = document.createElement("button");
  button.type = "button"; // must not submit the form
  button.className = "example-btn";
  button.textContent = example.label;
  button.title = example.text;
  button.addEventListener("click", () => {
    messageInput.value = example.text;
    clearError();
    successEl.hidden = true;
    messageInput.focus();
  });
  exampleButtons.append(button);
});

// On page open: show the empty dashboard, then fill it with the saved tickets.
renderDashboard();
checkBackendHealth();
reloadTickets();

// Loads saved tickets on page open, when a classification completes and after review.
async function reloadTickets() {
  try {
    await loadTickets();
    renderDashboard();
  } catch (error) {
    // Simple red error message in both lists if the tickets cannot be loaded.
    state.classified = [];
    state.review = [];
    renderDashboard();
    renderList(classifiedList, [], error.message, true);
    renderList(reviewList, [], error.message, true);
  }
}

messageInput.addEventListener('keydown', event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    form.requestSubmit();
  }
});
window.addEventListener('message', event => {
  if (event.origin === window.location.origin &&
      event.data?.type === 'rollback-classification-updated') reloadTickets();
});
