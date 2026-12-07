// Manual customer interface: send every message directly to the classifier.
// No multi-turn LLM chat, greeting path, retrieval, policies or customer lookup.
(() => {
  const messages = document.getElementById('messages');
  const composer = document.getElementById('chat-composer');
  const form = document.getElementById('form');
  const input = document.getElementById('input');
  const button = document.getElementById('send');
  const status = document.getElementById('send-status');
  const scroll = document.getElementById('scroll');
  const api = window.APP_CONFIG.apiBaseUrl;


  // Keep the input naturally sized without a draggable resize control or visible scrollbars.
  // Longer drafts can still be scrolled inside the textarea once its maximum height is reached.
  function fitInput() {
    input.style.height = 'auto';
    input.style.height = Math.min(input.scrollHeight, 180) + 'px';
  }
  input.addEventListener('input', fitInput);
  fitInput();

  function addMessage(kind, text, note) {
    const message = document.createElement('div');
    message.className = 'message ' + kind;
    message.textContent = text;
    if (note) {
      const small = document.createElement('small');
      small.textContent = note;
      message.append(small);
    }
    messages.append(message);
    scroll.scrollTop = scroll.scrollHeight;
  }

  // Nine category examples plus the historical Human Review suggestion. Click only inserts text.
  const exampleButtons = document.getElementById('chat-example-buttons');
  const examples = [
    ['ACCOUNT', 'I cannot sign in to my account because I forgot my password.'],
    ['ORDER', 'I placed an order yesterday and would like to cancel it.'],
    ['INVOICE', 'Could you send me the invoice for my recent purchase?'],
    ['CONTACT', 'How can I contact a customer service representative?'],
    ['PAYMENT', 'My card payment was declined, but the amount was deducted.'],
    ['FEEDBACK', 'I would like to share feedback about my shopping experience.'],
    ['REFUND', 'I returned the damaged product and would like to know when my refund will arrive.'],
    ['DELIVERY', 'What delivery methods and estimated arrival times are available?'],
    ['SHIPPING', 'I need to change the delivery address for my order.'],
    // Frontend-only suggestion, not an additional classification category.
    ['Human Review', 'Something is odd, I do not know what to say here.'],
  ];
  examples.forEach(([label, text]) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = label;
    button.title = text;
    button.addEventListener('click', () => {
      composer.hidden = false;
      input.value = text;
      fitInput();
      input.focus();
    });
    exampleButtons.append(button);
  });

  input.addEventListener('keydown', event => {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      form.requestSubmit();
    }
  });

  form.addEventListener('submit', async event => {
    event.preventDefault();
    const text = input.value.trim();
    if (!text || button.disabled) return;
    addMessage('user', text);
    input.value = '';
    fitInput();
    button.disabled = true;
    input.disabled = true;
    status.textContent = 'Classifying…';
    try {
      // This chat uses the server's saved Classification priority, including fallbacks.
      const response = await fetch(api + '/classify', {
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body:JSON.stringify({text})
      });
      const data = await response.json();
      if (!response.ok) throw Error(data.error?.message || 'Classification failed');
      const confidence = Number.isFinite(data.confidence)
        ? ' · ' + Math.round(data.confidence * 100) + '% confidence' : '';
      const summary = data.status === 'human_review'
        ? 'Human Review · ' + (data.review_reason === 'all_models_unavailable'
          ? 'No model available — awaiting manual classification'
          : (data.category || 'Uncertain classification'))
        : 'Category: ' + data.category;
      addMessage('classification', summary + confidence, 'Ticket ' + data.ticket_id);
      window.parent.postMessage({type:'rollback-classification-updated'}, window.location.origin);
    } catch (e) {
      addMessage('classification error', 'Unable to classify this message.', e.message);
    } finally {
      status.textContent = '';
      input.disabled = false;
      button.disabled = false;
      input.focus();
    }
  });
})();
