// Classification-only fallback order. Each slot represents ONE connected model.
// Only the backend persists and validates identifiers; no credentials in browser storage.
(() => {
  const byId = id => document.getElementById(id);
  const toggle = byId('staff-settings-tab');
  const dashboard = byId('staff-dashboard-tab');
  const panel = byId('staff-settings-panel');
  const dashboardSections = [...document.querySelectorAll('.screen-staff > .dash-section')];
  const strip = byId('classification-priority-list');
  const save = byId('classification-priority-save');
  const notice = byId('classification-priority-status');
  const error = byId('classification-priority-error');
  const refresh = byId('staff-api-refresh');
  const statusList = byId('staff-api-status-list');
  const summary = byId('staff-api-status-summary');
  const checked = byId('staff-api-checked');
  const api = window.APP_CONFIG.apiBaseUrl;
  const logos = {openai:'openai.svg',gemini:'gemini.svg',
    'local:qwen3':'qwen.svg','local:gemma3':'gemma.svg',
    'local:phi4mini':'phi.svg','local:llama32':'llama.svg'};
  const shortNames = {'local:qwen3':'Qwen3 4B','local:gemma3':'Gemma 3 4B',
    'local:phi4mini':'Phi-4 Mini','local:llama32':'Llama 3.2 3B',
    openai:'GPT-4.1 mini','openai:gpt-4.1':'GPT-4.1',
    gemini:'Gemini 3.5 Flash-Lite',
    'gemini:gemini-3.1-flash-lite':'Gemini 3.1 Flash-Lite'};
  const stateNames = {connected:'Connected',not_configured:'Not configured',
    disconnected:'Disconnected',test_stopped:'Stopped in Shoply (test)',not_installed:'Not installed',
    not_served:'Not served',unverified:'Not verified'};
  let models = new Map();
  let statuses = new Map();
  let orderedIds = [];
  let storedOrder = [];
  let dirty = false;
  let active = false;
  let checking = false;
  let dragging = null;
  let finger = null;

  // The order now belongs to the server; older one-model selection must not override it.
  window.ShoplyTicketProvider = null;
  window.ShoplyTicketLocalModel = null;
  window.ShoplyTicketCloudModel = null;

  // Both navigation buttons remain visible, regardless of the selected view.
  function showView(view) {
    const settings = view === 'settings';
    const wasSettings = !panel.hidden;
    panel.hidden = !settings;
    dashboardSections.forEach(el => { el.hidden = settings; });
    toggle.setAttribute('aria-expanded', String(settings));
    toggle.setAttribute('aria-pressed', String(settings));
    dashboard.setAttribute('aria-pressed', String(!settings));
    toggle.classList.toggle('is-active', settings);
    dashboard.classList.toggle('is-active', !settings);
    if (settings && !wasSettings) refreshStatus();
  }
  toggle.addEventListener('click', () => showView('settings'));
  dashboard.addEventListener('click', () => showView('dashboard'));
  showView('dashboard');

  function avatar(model) {
    const wrapper = document.createElement('span');
    wrapper.className = 'staff-api-avatar';
    wrapper.setAttribute('aria-hidden','true');
    const file = logos[model.id] || logos[model.provider];
    if (file) {
      const img = document.createElement('img');
      img.src = 'assets/providers/' + file;
      img.alt = ''; img.width = 36; img.height = 36;
      wrapper.append(img);
    }
    return wrapper;
  }
  function badge(code) {
    const item = document.createElement('span');
    item.className = 'staff-api-state ' + (code === 'connected' ? 'is-connected' :
      code === 'unverified' ? 'is-unverified' : 'is-disconnected');
    const dot = document.createElement('span');
    dot.className = 'staff-api-dot'; dot.setAttribute('aria-hidden','true');
    const name = document.createElement('span');
    name.textContent = stateNames[code] || 'Checking';
    item.append(dot,name);
    return item;
  }
  const connectedIds = () => [...statuses.values()]
    .filter(item => item.status === 'connected' && models.has(item.id))
    .map(item => item.id);

  function updateMessage() {
    if (dirty) {
      const missing = orderedIds.some(id => statuses.get(id)?.status !== 'connected');
      notice.textContent = missing ?
        'Saved priority unchanged. Restore unavailable models before saving a new order.' :
        'Changed order — select Save priority to apply.';
      save.disabled = orderedIds.length === 0 || missing;
    } else if (orderedIds.length) {
      notice.textContent = active ?
        'Saved. The first model stays primary even if it disconnects; fallback order is unchanged.' :
        'Default priority. Select Save priority to activate fallback.';
      save.disabled = active;
    } else {
      notice.textContent = 'No connected models are available for classification.';
      save.disabled = true;
    }
  }
  function place(fromId, toId) {
    if (!fromId || !toId || fromId === toId) return;
    const from = orderedIds.indexOf(fromId), to = orderedIds.indexOf(toId);
    if (from < 0 || to < 0) return;
    const result = [...orderedIds];
    result.splice(from,1);
    result.splice(to,0,fromId);
    orderedIds = result;
    dirty = true;
    renderSlots();
  }
  function move(modelId, direction) {
    const index = orderedIds.indexOf(modelId);
    if (index < 0 || index + direction < 0 || index + direction >= orderedIds.length) return;
    place(modelId, orderedIds[index+direction]);
  }
  function clearDrop() {
    strip.querySelectorAll('.is-drag-target').forEach(el => el.classList.remove('is-drag-target'));
  }
  function targetAt(x,y) {
    return document.elementFromPoint(x,y)?.closest('.staff-priority-slot')?.dataset.modelId || null;
  }
  function renderSlots() {
    strip.replaceChildren();
    strip.setAttribute('aria-label', 'Saved classification fallback order, left to right; unavailable models remain visible');
    orderedIds.forEach((id,index) => {
      const model = models.get(id);
      if (!model) return;
      const slot = document.createElement('li');
      slot.className = 'staff-priority-slot';
      slot.dataset.modelId = id;
      const rank = document.createElement('span');
      rank.className = 'staff-priority-number';
      rank.textContent = String(index + 1);
      const role = document.createElement('span');
      role.className = 'staff-priority-role';
      role.textContent = index === 0 ? 'PRIMARY' : 'FALLBACK ' + index;
      const handle = document.createElement('div');
      handle.className = 'staff-priority-handle';
      handle.textContent = '⠿';
      handle.title = 'Drag left or right to change priority';
      handle.setAttribute('role','img');
      handle.setAttribute('aria-label','Drag ' + (shortNames[id] || model.model));
      handle.draggable = true;
      handle.addEventListener('dragstart', ev => {
        dragging = id;
        ev.dataTransfer.effectAllowed = 'move';
        ev.dataTransfer.setData('text/plain',id);
      });
      handle.addEventListener('dragend',() => {dragging = null; clearDrop();});
      slot.addEventListener('dragover', ev => {
        if (dragging && dragging !== id) {
          ev.preventDefault(); ev.dataTransfer.dropEffect = 'move';
          clearDrop(); slot.classList.add('is-drag-target');
        }
      });
      slot.addEventListener('dragleave',() => slot.classList.remove('is-drag-target'));
      slot.addEventListener('drop', ev => {
        ev.preventDefault(); clearDrop();
        const source = dragging || ev.dataTransfer.getData('text/plain');
        dragging = null; place(source,id);
      });
      // iPad touch dragging, in addition to native mouse drag-and-drop.
      handle.addEventListener('pointerdown',ev => {
        if (ev.pointerType === 'mouse') return;
        finger = {id, pointerId:ev.pointerId};
        handle.setPointerCapture(ev.pointerId);
        ev.preventDefault();
      });
      handle.addEventListener('pointermove',ev => {
        if (!finger || finger.pointerId !== ev.pointerId) return;
        const target = targetAt(ev.clientX,ev.clientY);
        clearDrop();
        const element = [...strip.children].find(item => item.dataset.modelId === target);
        if (element && target !== finger.id) element.classList.add('is-drag-target');
      });
      handle.addEventListener('pointerup',ev => {
        if (!finger || finger.pointerId !== ev.pointerId) return;
        const target = targetAt(ev.clientX,ev.clientY);
        const source = finger.id;
        finger = null; clearDrop(); place(source,target);
      });
      handle.addEventListener('pointercancel',() => {finger = null; clearDrop();});
      const name = document.createElement('strong');
      name.className = 'staff-priority-model-name';
      name.textContent = shortNames[id] || model.model;
      name.title = model.model;
      const provider = document.createElement('span');
      provider.className = 'staff-priority-provider';
      provider.textContent = model.provider === 'local' ? 'LOCAL' : model.provider.toUpperCase();
      const state = document.createElement('div');
      state.className = 'staff-priority-connected';
      state.append(badge(statuses.get(id)?.status || 'unverified'));
      const moves = document.createElement('div');
      moves.className = 'staff-priority-moves';
      for(const [delta,symbol] of [[-1,'←'],[1,'→']]) {
        const button = document.createElement('button');
        button.type = 'button';
        button.textContent = symbol;
        button.className = 'staff-priority-move';
        button.disabled = index + delta < 0 || index + delta >= orderedIds.length;
        button.title = 'Move model ' + (delta < 0 ? 'left' : 'right');
        button.setAttribute('aria-label',button.title + ': ' + name.textContent);
        button.addEventListener('click',() => move(id,delta));
        moves.append(button);
      }
      const numberRow = document.createElement('div');
      numberRow.className = 'staff-priority-heading-row';
      numberRow.append(rank,role);
      slot.append(numberRow,handle,avatar(model),name,provider,state,moves);
      strip.append(slot);
    });
    updateMessage();
  }
  function reconcile(ids) {
    // An actual outage must NOT remove the saved primary: otherwise a stopped
    // Qwen3 would appear silently absent rather than being tried and failing.
    const visible = active ? [...models.keys()] : ids;
    const next = orderedIds.filter(id => visible.includes(id));
    for (const entry of storedOrder) if (visible.includes(entry.model_id) && !next.includes(entry.model_id)) next.push(entry.model_id);
    for (const id of visible) if (!next.includes(id)) next.push(id);
    orderedIds = next;
    renderSlots();
  }

  async function controlModel(item, button) {
    const cloud = item.provider !== 'local';
    const stopping = cloud ?
      item.status !== 'test_stopped' : item.status === 'connected';
    if (stopping && (!active || dirty)) {
      summary.textContent = 'Save the desired fallback priority before stopping a model.';
      return;
    }
    const action = stopping ? 'stop' : 'start';
    const label = shortNames[item.id] || item.model;
    const question = cloud ?
      (stopping ?
        'Shoply will block requests to this cloud model for the fallback test. The provider itself will NOT be stopped. Continue?' :
        'Allow Shoply to call this cloud model again?') :
      (stopping ?
        'This really stops the local model process. The saved fallback order stays unchanged. Continue?' :
        'Restart the local model runtime on this MacBook?');
    if (!window.confirm((stopping ? 'STOP ' : 'START ') + label + '?\n\n' + question)) return;
    button.disabled = true;
    button.textContent = stopping ? 'Stopping…' : 'Starting…';
    const endpoint = cloud ? '/cloud-model-test-control' : '/local-runtime-control';
    try {
      const response = await fetch(api + endpoint, {
        method: 'POST',
        headers: {'Content-Type':'application/json', 'X-Local-Runtime-Control':'explicit'},
        body: JSON.stringify({action, model_id:item.id})
      });
      const result = await response.json();
      if (!response.ok) throw Error(result.error?.message || 'Model control failed');
      await refreshStatus();
      // Confirm the returned status rather than assuming that a click succeeded.
    } catch (err) {
      summary.textContent = err.message || 'Could not control this model.';
      button.disabled = false;
      button.textContent = stopping ? 'Stop' : 'Start';
    }
  }

  async function refreshStatus() {
    if (checking) return;
    checking = true;
    refresh.disabled = true;
    try {
      const r = await fetch(api + '/model-status',{cache:'no-store'});
      if (!r.ok) throw Error('Model connection status unavailable');
      const data = await r.json();
      const entries = data.models || [];
      statuses = new Map(entries.map(entry => [entry.id,entry]));
      statusList.replaceChildren();
      let total=0;
      for(const item of entries) {
        if (item.status === 'connected') total++;
        const row = document.createElement('div');
        row.className = 'staff-api-status-row';
        row.setAttribute('role','listitem');
        const ident = document.createElement('div');
        ident.className = 'staff-api-identity';
        const title = document.createElement('strong');
        title.textContent = item.label;
        const detail = document.createElement('span');
        detail.textContent = item.model;
        ident.append(title,detail);
        row.append(avatar(item),ident,badge(item.status));
        const isLocal = item.provider === 'local';
        const canControl = isLocal ?
          (item.status === 'connected' || item.status === 'disconnected') :
          (item.status === 'connected' || item.status === 'unverified' || item.status === 'test_stopped');
        if (canControl) {
          const control = document.createElement('button');
          const stopped = isLocal ?
            item.status === 'disconnected' : item.status === 'test_stopped';
          control.type = 'button';
          control.className = 'staff-local-runtime-button';
          control.textContent = stopped ? 'Start' : 'Stop';
          control.setAttribute('aria-label',control.textContent + ' model ' + item.label);
          control.disabled = !stopped && (!active || dirty);
          control.title = control.disabled ?
            'Save the desired fallback priority before stopping this model.' :
            (isLocal ?
              'Stop/start the local process; the saved priority remains unchanged.' :
              'Only blocks cloud requests in Shoply for testing; it does not stop the provider.');
          control.addEventListener('click',() => controlModel(item,control));
          row.append(control);
        }
        statusList.append(row);
      }
      summary.textContent = total + ' of ' + entries.length + ' models connected · cloud Stop blocks requests only within Shoply';
      checked.textContent = 'Last checked ' + new Date().toLocaleTimeString([],{hour:'2-digit',minute:'2-digit'});
      reconcile(connectedIds());
    } catch(err) {
      summary.textContent = 'Could not check model connectivity.';
      checked.textContent = 'Please refresh. Current priority slots are unchanged.';
    } finally {checking = false; refresh.disabled = false;}
  }

  async function load() {
    try {
      const responses = await Promise.all([
        fetch(api + '/providers',{cache:'no-store'}),
        fetch(api + '/classification-priority',{cache:'no-store'})
      ]);
      if (responses.some(r => !r.ok)) throw Error('Classification priority unavailable');
      const [providerData,priorityData] = await Promise.all(responses.map(r => r.json()));
      models = new Map((providerData.models || []).map(m => [m.id,m]));
      storedOrder = priorityData.order || [];
      active = Boolean(priorityData.active);
      orderedIds = [];
      await refreshStatus();
    } catch(err) {
      error.textContent = err.message || 'Could not load priority';
      error.hidden = false;
      notice.textContent = 'Classification priority is unavailable';
      save.disabled = true;
    }
  }
  save.addEventListener('click',async () => {
    save.disabled=true;
    error.hidden=true;
    notice.textContent = 'Saving model priority…';
    try {
      const order = orderedIds.map(id => ({provider:models.get(id).provider,model_id:id}));
      const res=await fetch(api + '/classification-priority',{
        method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({order})
      });
      const data=await res.json();
      if (!res.ok) throw Error(data.error?.message || 'Save failed');
      storedOrder=data.order;
      active=true;
      dirty=false;
      updateMessage();
      await refreshStatus();
    } catch(e) {
      error.hidden=false;
      error.textContent=e.message || 'Unable to save priority';
      notice.textContent = 'Not saved. Refresh and try again.';
      save.disabled=false;
    }
  });
  refresh.addEventListener('click',refreshStatus);
  toggle.addEventListener('click',() => {if (!panel.hidden && models.size) refreshStatus();});
  setInterval(() => {if (!panel.hidden && models.size) refreshStatus();},30000);
  load();
})();
