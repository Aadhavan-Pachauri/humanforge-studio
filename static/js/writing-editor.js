(function () {
  const { HF, $, $$ } = window;
  const icon = name => `<img class="rail-icon" src="/static/assets/icons/${name}.svg" width="20" height="20" alt="">`;
  const esc = HF.esc;
  HF.writingEditor = async function (view, kind) {
    const humanizer = kind === 'humanize';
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
          <div class="writing-options">${humanizer ? `<select id="weModel" data-tip-title="Humanizer model" data-tip="12B = specialised detector-bypass model (3.9 GB, Kaggle GPU). BART = 406M encoder-decoder (1.6 GB, runs on Mac, best for style transfer). T5 = 250M encoder-decoder (1 GB, fastest, Apache-2.0)."><option value="auto">Auto (best available)</option><option value="12b">12B Humanizer (IQ2_XS QAT)</option><option value="bart">BART-large (406M)</option><option value="t5">Flan-T5-base (250M)</option><option value="configured">My endpoint</option></select>` : '<label for="weStrength" data-tip-title="Rewrite strength" data-tip="Steers the paraphrasing model toward a more conservative or more substantial rewrite. It is not a measured quality score.">Rewrite strength</label><input id="weStrength" type="range" min="10" max="100" step="5" value="65">'}</div>
        </div>
        ${!humanizer ? `<div class="mode-custom" id="weCustom" ${draft.mode==='custom'?'':'hidden'}><label for="weInstruction">Your mode</label><input id="weInstruction" maxlength="500" placeholder="For example: clear, friendly language for a project update…"></div>` : ''}
        <div class="writing-body">
          <div class="writing-column">
            <label class="sr-only" for="weInput">Original text</label>
            <textarea id="weInput" spellcheck="true" placeholder="${humanizer ? 'Paste your draft to humanize it with the specialised 12B model.' : 'To rewrite text, enter or paste it here and press Paraphrase.'}" aria-describedby="weStatus">${esc(draft.input)}</textarea>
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
        <div class="writing-status" id="weStatus" role="status"><span>${humanizer ? 'Author-native completion format. Review factual details and formatting; this model can restructure text.' : 'Full-sentence rewriting, separate from the humanizer.'}</span><span id="weEngine">No inference yet</span></div>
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
      const custom=$('#weInstruction',view)?.value || '';
      if(!humanizer && draft.mode==='custom' && !custom.trim())return showError(new Error('Describe your custom mode first.'));
      busy=true;panel.hidden=true;HF.setLoading(run,true,'Working…');message('Queued on Kaggle. The browser does not run the model.');
      const current=++generation;
      try {
        const isPdf=humanizer && draft.document;
        const selectedModel = humanizer ? ($('#weModel',view)?.value || 'auto') : 'auto';
        const job = isPdf
          ? await HF.api(`/api/document/${draft.document}/humanize-jobs`,{method:'POST',body:{model:selectedModel,options:{}}})
          : await HF.api('/api/writing-jobs',{method:'POST',body:{kind,request:humanizer?{text,model:selectedModel,options:{}}:{text,mode:draft.mode,strength:Number($('#weStrength',view).value),custom_instruction:custom}}});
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
            if(result.note)message(result.note);
            draft.versions.push({mode:humanizer?'Humanize':labels[draft.mode],text:result.output});draft.versions=draft.versions.slice(-8);
            $('#weEngine',view).textContent=result.engine || 'Engine not reported';
            message('Completed. Review names, numbers, quotations and formatting before use.');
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
