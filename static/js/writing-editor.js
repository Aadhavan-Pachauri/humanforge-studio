(function () {
  const { HF, $, $$ } = window;
  const icon = name => `<img class="rail-icon" src="/static/assets/icons/${name}.svg" width="20" height="20" alt="">`;
  const esc = HF.esc;
  HF.writingEditor = async function (view, kind) {
    const humanizer = kind === 'humanize';
    let ready = null;
    if (humanizer) { try { ready = (await HF.api('/api/health')).readiness || null; } catch {} }
    const available = (flag) => !ready || ready.mode === 'mock' || !!ready[flag];
    const modelOpt = (value, label, flag) => `<option value="${value}"${available(flag) ? '' : ' disabled'}>${label}${available(flag) || !flag ? '' : ' — not available'}</option>`;
    const modelSelect = `<select id="weModel" data-tip-title="Humanizer model" data-tip="Auto uses Humanizer Stack v2 (best local quality, slower): the reversed-SFT copy drafts rewrites, cadence edits add contractions/plain words/sentence splits, guards reject invented quotes, repetition and meaning drift, and the Critic ranks drafts with an independent local ChatGPT-RoBERTa detector plus the local e5 detector. No external API is called. Pick Style v2 for fast single-model edits; Focus-1/GAN/Remote are experimental. Edit strength maps to 10/30/50/70/100% change control (81-100 = rewrite whole sentences); at strength 100 drafts meeting the 50% word-change floor beat below-target drafts. Only one humanizer stays loaded at a time. No model guarantees bypassing every detector — review the result yourself."><option value="auto">Auto (Stack v2 — best, slower)</option>${modelOpt('flan-t5-base-style','T5-base · Style v2 · clean rewrite (default)','flan_t5_base_style_downloaded')}${modelOpt('style-stack','Humanizer Stack v2 · reversed-SFT copy + cadence + critic (experimental)','stack2_downloaded')}${modelOpt('flan-t5-base-focus','T5-base · Focus-1 · remote SFT (experimental, aggressive)','flan_t5_base_focus_downloaded')}${modelOpt('flan-t5-base-gan','T5-base · GAN adversarial (2 rounds, experimental)','flan_t5_base_gan_downloaded')}${modelOpt('flan-t5-base-remote','T5-base · Remote SFT v1 (underfit, experimental)','flan_t5_base_remote_downloaded')}${modelOpt('flan-t5-base-cc','T5-base · change-conditioned SFT (Edit strength 0→100%)','flan_t5_base_cc_downloaded')}${modelOpt('flan-t5-base-ft','T5-base · custom SFT copy (ours, 250M)','flan_t5_base_ft_downloaded')}${modelOpt('stack','Humanizer Stack v1 · ft drafts + cadence + critic','flan_t5_base_ft_downloaded')}${modelOpt('rnn','RNN Refiner Humanizer · custom architecture, 3-4 rounds','rnn_humanizer_downloaded')}${modelOpt('flan-t5-base','T5-base · danibor/flan-t5-base-humanizer (HF, 250M)','flan_t5_base_downloaded')}${modelOpt('textsight-t5-base','T5-base · textsightai/humanizer-t5-base (250M)','textsight_t5_base_downloaded')}${modelOpt('t5','T5-small · textsightai/humanizer-t5-small (60M)','t5_small_downloaded')}${modelOpt('bart','BART-large (406M, heavy)','bart_downloaded')}${modelOpt('open4b','Open Humanizer 4B (2.5 GB, ~3 GB RAM)','open4b_downloaded')}${modelOpt('12b','12B Humanizer (3.9 GB, GPU only)','humanizer_downloaded')}${modelOpt('configured','My endpoint','custom_humanizer')}</select>`;
    const action = humanizer ? 'Humanize' : 'Paraphrase';
    const modes = ['standard','fluency','formal','academic','simple','creative','expand','shorten','custom'];
    const labels = {standard:'Standard',fluency:'Fluency',formal:'Formal',academic:'Academic',simple:'Simple',creative:'Creative',expand:'Expand',shorten:'Shorten',custom:'Custom'};
    HF.state.writingDrafts ||= {};
    const draft = HF.state.writingDrafts[kind] ||= {input:'', output:'', versions:[], mode:'standard', document:null};
    let busy = false, lastResult = null;
    let generation = 0;
    view.innerHTML = `
      <section class="writing-surface" aria-label="${action} workspace">
        <div class="writing-toolbar">
          <div class="writing-modes" role="tablist" aria-label="${humanizer ? 'Humanizer' : 'Paraphrasing modes'}">
            ${humanizer ? '<button class="active" role="tab" aria-selected="true" type="button">Humanize</button>' : modes.map(m=>`<button type="button" role="tab" data-mode="${m}" aria-selected="${m===draft.mode}" class="${m===draft.mode?'active':''}">${labels[m]}</button>`).join('')}
          </div>
          <div class="writing-options">${humanizer ? modelSelect : '<label for="weStrength" data-tip-title="Rewrite strength" data-tip="Steers the paraphrasing model toward a more conservative or more substantial rewrite. It is not a measured quality score.">Rewrite strength</label><input id="weStrength" type="range" min="10" max="100" step="5" value="65">'}</div>
        </div>
        ${humanizer ? `<div class="mode-custom" id="weOptions" aria-label="Humanizer options">
          <label class="small" data-tip-title="Voice" data-tip="Voice for models that accept editing instructions. The trained T5/BART checkpoints use their own fixed prompt format.">Voice <select id="weTone"><option value="natural">Natural</option><option value="casual">Casual</option><option value="professional">Professional</option><option value="academic">Academic</option></select></label>
          <label class="small" data-tip-title="Edit strength" data-tip="Controls rewrite length budget and beam search depth. Higher values allow a fuller rewrite; lower values keep output closer to the original length.">Edit strength <input id="weStrength" type="range" min="10" max="100" step="5" value="60"> <span id="weStrengthVal">60</span></label>
          <label class="small" data-tip-title="Temperature" data-tip="Sampling temperature for T5/BART (0.9 default; 0 uses deterministic beam search and above 0.1 uses sampling). Open Humanizer 4B samples between 0.90 and 1.10.">Temperature <input id="weTemperature" type="range" min="0" max="1.5" step="0.05" value="0.9"> <span id="weTemperatureVal">0.90</span></label>
          <label class="small" data-tip-title="Max new tokens" data-tip="Maximum generated tokens per section. 0 = automatic based on text length. Larger documents are split into sections automatically.">Max tokens <input id="weMaxTokens" type="number" min="0" max="2048" value="0" style="width:72px"></label>
          <label class="small" data-tip-title="Passes (double run)" data-tip="T5/BART only: 1 runs once; 2 runs the model again on its own best output (double run) and keeps the lowest-scoring fact-safe draft; 3 adds a third pass. Open Humanizer 4B ignores this because it already drafts four candidates.">Passes <select id="wePasses"><option value="1">1</option><option value="2" selected>2 (double run)</option><option value="3">3</option></select></label>
          <label class="small" data-tip-title="Protect names &amp; numbers" data-tip="Verifies that numbers, URLs and quotations from your text survive. If a rewrite changes them, it retries deterministically and otherwise keeps the original section."><input id="wePreserve" type="checkbox" checked> Protect names &amp; numbers</label>
          <label class="small" data-tip-title="Keep headings &amp; lists" data-tip="Restores markdown headings and list markers that the rewrite may have dropped."><input id="weStructure" type="checkbox" checked> Keep headings &amp; lists</label>
        </div>` : ''}
        ${!humanizer ? `<div class="mode-custom" id="weCustom" ${draft.mode==='custom'?'':'hidden'}><label for="weInstruction">Your mode</label><input id="weInstruction" maxlength="500" placeholder="For example: clear, friendly language for a project update…"></div>` : ''}
        <div class="writing-body">
          <div class="writing-column">
            <label class="sr-only" for="weInput">Original text</label>
            <textarea id="weInput" spellcheck="true" placeholder="${humanizer ? 'Paste your draft to humanize it with the specialised model.' : 'To rewrite text, enter or paste it here and press Paraphrase.'}" aria-describedby="weStatus">${esc(draft.input)}</textarea>
            <div class="writing-sample-actions" id="weEmptyActions" ${draft.input?'hidden':''}><button class="btn btn-ghost btn-sm" type="button" id="wePaste">Paste</button><button class="btn btn-ghost btn-sm" type="button" id="weSample">Try sample text</button></div>
            <div class="writing-bottom"><span id="weInputCount">0 words</span><span class="spacer"></span><button class="btn btn-primary primary-action" type="button" id="weRun">${action}</button></div>
          </div>
          <div class="writing-column">
            <div id="weOutput" class="writing-result" role="textbox" aria-label="Rewritten text (editable)" aria-multiline="true" contenteditable="true" spellcheck="true">${draft.output ? esc(draft.output) : '<span class="empty" contenteditable="false">Your result will appear here.</span>'}</div>
            <div class="writing-bottom"><span id="weOutputCount">0 words</span><span class="spacer"></span><button class="btn btn-ghost btn-sm" id="weListen" type="button">Listen</button><button class="btn btn-ghost btn-sm" id="weCopy" type="button">Copy all</button><button class="btn btn-ghost btn-sm" id="weDownload" type="button">Download</button></div>
          </div>
          <aside class="writing-rail" aria-label="Editor tools">
            <button type="button" id="weHistory">${icon('history')}History</button>
            <button type="button" id="weCompare">${icon('arrows-shuffle')}Compare</button>
            <button type="button" id="weStats">${icon('align-left')}Statistics</button>
            <a href="#/settings">${icon('settings')}Settings</a>
            <a href="#/models">${icon('cpu')}Models</a>
          </aside>
        </div>
        <div class="writing-status" id="weStatus" role="status"><span>${humanizer ? 'Selective editing with a specialised model. Review names, numbers, quotations and formatting before use.' : 'Full-sentence rewriting, separate from the humanizer.'}</span><span id="weEngine">No inference yet</span></div>
        <div class="writing-toolbar" style="min-height:50px"><label class="btn btn-ghost btn-sm" for="weFile">Upload document</label><input id="weFile" type="file" accept=".pdf,.txt,.md" class="sr-only"><button class="btn btn-ghost btn-sm" id="weClear" type="button">Clear</button><button class="btn btn-ghost btn-sm" id="weSend" type="button">Check with AI Detector</button><a class="btn btn-ghost btn-sm" href="/editor">Design editor & PDF export</a></div>
        <div class="writing-popover" id="wePanel" hidden></div>
      </section>`;
    const input = $('#weInput',view), out = $('#weOutput',view), panel = $('#wePanel',view), run = $('#weRun',view);
    function counts() {
      $('#weInputCount',view).textContent = `${HF.words(input.value)} words`;
      $('#weOutputCount',view).textContent = `${HF.words(draft.output)} words`;
      $('#weEmptyActions',view).hidden = !!input.value;
    }
    function setInput(text) { input.value=text; draft.input=text; counts(); }
    function setOutput(text, highlight=true) {
      draft.output=text;
      out.innerHTML = highlight ? HF.diffHighlight(input.value,text) : esc(text);
      counts();
    }
    function message(text) { $('#weStatus',view).firstElementChild.textContent=text; }
    function showError(error) {
      panel.hidden=false;
      panel.innerHTML=`<p role="alert">${esc(error.message || error)}</p><a href="#/models" style="text-decoration:underline">Configure, download and load the required model</a>`;
      message('No result was substituted. Your original text is unchanged.');
    }
      if(humanizer){
        $('#weStrength',view).addEventListener('input',()=>$('#weStrengthVal',view).textContent=$('#weStrength',view).value);
        $('#weTemperature',view).addEventListener('input',()=>$('#weTemperatureVal',view).textContent=Number($('#weTemperature',view).value).toFixed(2));
      }
    input.oninput=()=>{draft.input=input.value;draft.document=null;counts();};
    out.oninput=()=>{draft.output=out.innerText;counts();};
    $('#wePaste',view).onclick=async()=>{try{setInput(await navigator.clipboard.readText());}catch{input.focus();HF.toast('Use your keyboard paste shortcut here.');}};
    $('#weSample',view).onclick=async()=>{const data=await HF.api('/api/examples');setInput(data.documents?.[0]?.text || '');};
    $('#weClear',view).onclick=()=>{generation++;busy=false;input.readOnly=false;HF.setLoading(run,false);draft.document=null;draft.output='';setInput('');out.innerHTML='<span class="empty">Your result will appear here.</span>';message('Cleared. Any previously queued job can still finish in the background.');};
    $$('[data-mode]',view).forEach(b=>b.onclick=()=>{
      draft.mode=b.dataset.mode;
      $$('[data-mode]',view).forEach(x=>{x.classList.toggle('active',x===b);x.setAttribute('aria-selected',String(x===b));});
      $('#weCustom',view).hidden=draft.mode!=='custom';
    });
    $('#weCopy',view).onclick=()=>draft.output ? HF.copy(draft.output) : HF.toast('Run the tool first.');
    $('#weListen',view).onclick=()=>draft.output ? HF.speak(draft.output) : HF.toast('There is no result to read.');
    $('#weSend',view).onclick=()=>{HF.state.handoffText=draft.output || input.value;location.hash='#/detector';};
    $('#weDownload',view).onclick=async()=>{
      if (!draft.output) return HF.toast('Run the tool before downloading a result.');
      if (humanizer && draft.document) {
        const response=await fetch(`/api/document/${draft.document}/export`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({format:'pdf'})});
        if (!response.ok) {const error=await response.json();return showError(new Error(error.detail || 'PDF export failed.'));}
        HF.download('humanized-document.pdf',await response.blob());
      } else HF.download(`${kind}.txt`,draft.output);
    };
    $('#weFile',view).onchange=async e=>{
      const file=e.target.files?.[0];if(!file)return;
      message('Importing document on Kaggle…');
      try {
        if(file.name.toLowerCase().endsWith('.pdf')) {
          const body=new FormData();body.append('file',file);
          const response=await fetch('/api/document/upload',{method:'POST',body});const document=await response.json();
          if(!response.ok)throw new Error(document.detail || 'PDF import failed.');
          setInput(document.pages.flatMap(p=>p.boxes.map(b=>b.text)).join('\n\n'));
          draft.document=humanizer ? document.id : null;
          message(`${document.pages.length} PDF pages imported. ${humanizer ? 'Humanize processes each extracted text box; Download checks layout safety.' : 'The paraphraser exports text. Use the design editor to lay it out as a PDF.'}`);
        } else {setInput(await file.text());draft.document=null;message(`Loaded ${file.name}`);}
      } catch(error){showError(error);} finally{e.target.value='';}
    };
    function togglePanel(html) {panel.innerHTML=html;panel.hidden=false;}
    $('#weStats',view).onclick=()=>{
      const sentences=(draft.output.match(/[^.!?]+[.!?]?/g)||[]).filter(s=>s.trim());
      togglePanel(`<h3>Writing statistics</h3><div class="grid grid-3"><div><strong>${HF.words(input.value)}</strong><br>Original words</div><div><strong>${HF.words(draft.output)}</strong><br>Result words</div><div><strong>${sentences.length}</strong><br>Result sentences</div></div><p class="muted small">${lastResult?.changed_fraction == null ? 'Change statistics appear after a run.' : `${Math.round(lastResult.changed_fraction*100)}% token-sequence change; this is not a meaning or quality score.`}</p>`);
    };
    $('#weCompare',view).onclick=()=>{
      const versions=draft.versions.slice(-2);
      togglePanel(`<h3>Compare results</h3>${versions.length<2?'<p>Run two modes or generate twice. The two real results will appear here.</p>':`<div class="grid grid-2">${versions.map(v=>`<section><strong>${esc(v.mode)}</strong><p style="white-space:pre-wrap">${esc(v.text)}</p></section>`).join('')}</div>`}`);
    };
    $('#weHistory',view).onclick=async()=>{
      const data=await HF.api(`/api/history?kind=${humanizer?'humanize':'paraphrase'}&limit=5`);
      togglePanel(`<h3>Recent runs</h3>${data.items.length?data.items.map(x=>`<button class="btn btn-ghost btn-sm" type="button" data-restore="${x.id}">${esc(x.title)}</button>`).join(' '):'<p>No saved runs yet.</p>'}`);
      $$('[data-restore]',panel).forEach(b=>b.onclick=async()=>{const item=await HF.api(`/api/history/${b.dataset.restore}`);setInput(item.input_text);setOutput(item.output_text);panel.hidden=true;});
    };
    run.onclick=async()=>{
      if(busy)return;
      const text=input.value.trim();if(!text){input.focus();return;}
      const vals=HF.settings?.values || {};
      const custom=$('#weInstruction',view)?.value || '';
      if(!humanizer && draft.mode==='custom' && !custom.trim())return showError(new Error('Describe your custom mode first.'));
      busy=true;panel.hidden=true;HF.setLoading(run,true,'Working…');message('Queued on Kaggle. The browser does not run the model.');
      const current=++generation;
      try {
        const isPdf=humanizer && draft.document;
        const selectedModel = humanizer ? ($('#weModel',view)?.value || 'auto') : 'auto';
        const job = isPdf
          ? await HF.api(`/api/document/${draft.document}/humanize-jobs`,{method:'POST',body:{model:selectedModel,options:{}}})
          : await HF.api('/api/writing-jobs',{method:'POST',body:{kind,request:humanizer?{text,model:selectedModel,options:{
              tone:$('#weTone',view).value,
              strength:Number($('#weStrength',view).value),
              temperature:Number($('#weTemperature',view).value),
              max_new_tokens:Number($('#weMaxTokens',view).value||0),
              passes:Number($('#wePasses',view)?.value||2),
              preserve_entities:$('#wePreserve',view).checked,
              keep_structure:$('#weStructure',view).checked,
              top_p:Number(vals["generation.top_p"] ?? 0.92),
              repetition_penalty:Number(vals["generation.repetition_penalty"] ?? 1.08),
              readability:vals["generation.readability"] || "keep",
              seed:Number(vals["generation.seed"] ?? 7),
            }}:{text,mode:draft.mode,strength:Number($('#weStrength',view).value),custom_instruction:custom}}});

        const url=isPdf?`/api/document-jobs/${job.id}`:`/api/writing-jobs/${job.id}`;
        const poll=async()=>{
          if(!document.getElementById('weInput') || current!==generation) {busy=false;return;}
          try {
            const state=await HF.api(url);
            if(state.state==='error')throw new Error(state.error);
            if(state.state!=='done') {message(isPdf?`${state.state}: ${state.completed_boxes}/${state.total_boxes} text boxes`:`${state.state} on Kaggle…`);return setTimeout(poll,1200);}
            let result=state.result;
            if(isPdf){const document=await HF.api(`/api/document/${draft.document}`);result={output:document.pages.flatMap(p=>p.boxes.map(b=>b.text)).join('\n\n'),engine:'Specialised humanizer: PDF text-box job'};}
            lastResult=result;setOutput(result.output);
            if(result.warnings?.length)togglePanel(`<h3>Review required</h3>${result.warnings.map(w=>`<p role="alert">${esc(w)}</p>`).join('')}`);
            draft.versions.push({mode:humanizer?'Humanize':labels[draft.mode],text:result.output});draft.versions=draft.versions.slice(-8);
            $('#weEngine',view).textContent=result.engine || 'Engine not reported';
            message(result.note || 'Completed. Review names, numbers, quotations and formatting before use.');
            busy=false;HF.setLoading(run,false);
          } catch(error){showError(error);busy=false;HF.setLoading(run,false);}
        };
        setTimeout(poll,300);
      } catch(error){showError(error);busy=false;HF.setLoading(run,false);}
    };
    if(HF.state.handoffText){setInput(HF.state.handoffText);HF.state.handoffText=null;}
    counts();
  };
})();
