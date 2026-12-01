"use strict";
const $ = (id) => document.getElementById(id);
const STEPS = [["setup","Consent"],["camera","Camera check"],["calibrate","Calibration"],["enroll","Face enrollment"],["scenarios","Guided tests"],["exam","Mock exam"],["finish","Finish"]];
const SAMPLE = "def solve(values):\n    seen = {}\n    for index, value in enumerate(values):\n        seen[value] = index\n    return seen\n";
const state = {config:null, session:null, step:"setup", stream:null, capturing:false, recording:false, signal:null, fps:0, trials:{}, active:null, runningTimer:null, camError:""};

function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
    else if (key === "class") el.className = value;
    else if (typeof value === "boolean") el[key] = value;
    else if (value !== undefined) el.setAttribute(key, value);
  }
  for (const child of children.flat(Infinity)) if (child !== null && child !== undefined) el.append(child);
  return el;
}
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
function toast(message) { const t = $("toast"); t.textContent = message; t.hidden = false; clearTimeout(toast.id); toast.id = setTimeout(() => (t.hidden = true), 5000); }
async function api(path, body, method) {
  const options = body === undefined ? {method: method || "GET"} : {method: method || "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)};
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Request failed.");
  return data;
}
const act = (name, body = {}) => api(`/api/active/${name}`, body);
function guarded(fn) { return async (...args) => { try { return await fn(...args); } catch (error) { toast(error.message); } }; }
function go(step) { state.step = step; render(); }
function pill(passed) { return passed === true ? h("span",{class:"pill pass"},"PASS") : passed === false ? h("span",{class:"pill fail"},"FAIL") : h("span",{class:"pill wait"},"NO DATA"); }

function renderSteps() {
  const index = STEPS.findIndex(([id]) => id === state.step);
  $("steps").replaceChildren(...STEPS.map(([id,label],i) => h("li",{class:i===index?"current":i<index?"done":"", "aria-current":i===index?"step":undefined}, h("b",{},String(i+1)), label)));
}
function render() {
  renderSteps();
  $("noteForm").hidden = !state.session;
  ({setup:viewSetup,camera:viewCamera,calibrate:viewCalibrate,enroll:viewEnroll,scenarios:viewScenarios,exam:viewExam,finish:viewFinish})[state.step]();
}
function stage(...nodes) { $("stage").replaceChildren(h("div",{},...nodes)); }
function select(id, label, options) { return h("div",{class:"field"},h("label",{for:id},label),h("select",{id,required:true},h("option",{value:""},"Choose"),options.map(([v,t])=>h("option",{value:v},t)))); }

function viewSetup() {
  const form = h("form",{onsubmit:guarded(async(e)=>{e.preventDefault();
    state.session = await api("/api/sessions",{participant_id:$("pid").value,device:$("device").value,lighting:$("lighting").value,glasses:$("glasses").value,consent:$("consent").checked,adult_or_guardian:$("adult").checked});
    state.trials={}; go("camera");})},
    h("div",{class:"form"},h("div",{class:"field"},h("label",{for:"pid"},"Anonymous participant ID"),h("input",{id:"pid",required:true,maxlength:"32",pattern:"[A-Za-z0-9_\\-]+",placeholder:"P01",autocomplete:"off"})),
    select("device","Camera",[["laptop_webcam","Laptop webcam"],["external_webcam","External webcam"],["other","Other"]]),select("lighting","Lighting",[["bright","Bright"],["normal","Normal"],["dim","Dim"],["backlit","Backlit"]]),select("glasses","Wearing glasses",[["no","No"],["yes","Yes"]])),
    h("div",{class:"notice"},h("strong",{},"What is recorded: "),"head angles, gaze direction, face count, identity match distance, timing of keyboard, mouse, paste and tab events, and test results. ",h("strong",{},"Not saved: "),"video, photos, face embeddings, key values, or typed answers."),
    h("div",{class:"checks"},h("label",{},h("input",{id:"consent",type:"checkbox",required:true}),"The participant understands this and agrees voluntarily. It does not affect any grade, and they may withdraw and have the session deleted."),h("label",{},h("input",{id:"adult",type:"checkbox",required:true}),"The participant is 18 or older, or a guardian has consented.")),
    h("div",{class:"actions"},h("button",{class:"primary"},"Start session")));
  stage(h("h1",{},"New test session"),h("p",{class:"lead"},"Use an ID such as P01. Do not enter a real name."),form);
}
async function startCamera() {
  if (state.stream) return;
  state.camError = "";
  state.stream = await navigator.mediaDevices.getUserMedia({video:{width:{ideal:1280},height:{ideal:720}},audio:false});
  $("video").srcObject = state.stream; $("nocam").hidden = true;
  await new Promise((resolve) => { if ($("video").readyState >= 1) resolve(); else $("video").onloadedmetadata = resolve; });
  const settings = state.stream.getVideoTracks()[0].getSettings();
  await act("camera",{width:settings.width,height:settings.height,fps:settings.frameRate,label:"camera"});
  state.capturing = true; captureLoop(); updateWatermark();
}
function stopCamera() { state.capturing=false; state.stream?.getTracks().forEach((t)=>t.stop()); state.stream=null; $("video").srcObject=null; $("nocam").hidden=false; $("watermark").hidden=true; }
async function captureLoop() {
  const video=$("video"), canvas=$("capture"), context=canvas.getContext("2d",{willReadFrequently:true}); canvas.width=640; canvas.height=360;
  const times=[];
  while(state.capturing){
    const started=performance.now();
    try{
      context.drawImage(video,0,0,640,360);
      const blob=await new Promise((resolve)=>canvas.toBlob(resolve,"image/jpeg",.8));
      if(!state.capturing) break;
      const response=await fetch("/api/active/frame",{method:"POST",headers:{"Content-Type":"image/jpeg"},body:blob});
      if(response.ok){state.signal=await response.json(); if(state.signal.faces>0) state.lastFaceAt=performance.now(); const now=performance.now(); times.push(now); while(times.length&&now-times[0]>2000) times.shift(); state.fps=times.length>2?(times.length-1)*1000/(now-times[0]):0; updateReadouts(); updateFaceWarning(); if(state.step==="camera") updateCameraChecks();}
    }catch{ await wait(300); }
    await wait(Math.max(0,100-(performance.now()-started)));
  }
}
function updateReadouts() {
  const s=state.signal||{}, n=(v)=>v===undefined?"-":Number(v).toFixed(1);
  const items=[["Faces",s.faces??"-"],["FPS",state.fps?state.fps.toFixed(1):"-"],["Gaze",s.gaze??"-"],["Engine",s.state??"-"],["Yaw",n(s.yaw)],["Pitch",n(s.pitch)],["Roll",n(s.roll)],["Identity distance",s.distance??state.lastDistance??"-"],["Calibrated",s.baseline?"Yes":"No"],["Enrolled",s.enrolled?"Yes":"No"],["Review events",s.review_count??0],["Recording",state.recording?"On":"Off"]];
  if(s.distance!==undefined) state.lastDistance=s.distance;
  $("readouts").replaceChildren(...items.map(([k,v])=>h("div",{},h("dt",{},k),h("dd",{},String(v)))));
}
function faceRecent(){ return state.lastFaceAt && performance.now()-state.lastFaceAt<2000; }
function updateFaceWarning(){
  const box=$("faceWarning"); if(!box)return;
  const lost=!faceRecent(), slow=state.fps&&state.fps<3;
  box.hidden=!(lost||slow); box.textContent=lost?"The camera cannot see your face. Face the camera and check the preview. Results while your face is missing are marked NO DATA.":"The camera is running slowly. Keep this window in front and close other camera apps.";
}
function updateWatermark(){ if(!state.session)return; const w=$("watermark"); w.hidden=false; w.textContent=`CONFIDENTIAL\nSESSION: ${state.session.id.slice(0,6).toUpperCase()}\nCANDIDATE: ${state.session.metadata.participant_id}\nTIME: ${new Date().toLocaleTimeString()}`; }
setInterval(()=>state.stream&&updateWatermark(),1000);

function viewCamera() {
  stage(h("h1",{},"Camera check"),h("p",{class:"lead"},"Sit as you would for an exam, with your face fully visible."),h("div",{id:"cameraChecks",class:"status"}),h("div",{class:"actions"},h("button",{id:"enableCam",class:"secondary",onclick:guarded(async()=>{try{await startCamera();}catch(e){throw new Error("Camera access failed. Allow camera access for this site and close other apps using it.");} updateCameraChecks();})},"Enable camera"),h("button",{id:"cameraNext",class:"primary",disabled:true,onclick:()=>go("calibrate")},"Continue")));
  updateCameraChecks();
}
function updateCameraChecks(){
  const box=$("cameraChecks"); if(!box)return; const s=state.signal||{}, checks=[["Camera connected",!!state.stream],["At least 5 FPS",state.fps>=5],["Exactly one face visible",s.faces===1],["Head pose measured",s.yaw!==undefined]];
  box.replaceChildren(...checks.map(([label,ok])=>h("div",{},label,ok?h("span",{class:"pill pass"},"OK"):h("span",{class:"pill wait"},"WAITING"))));
  const next=$("cameraNext"); if(next) next.disabled=!checks.every(([,ok])=>ok); const enable=$("enableCam"); if(enable) enable.disabled=!!state.stream;
}
function viewCalibrate(){ stage(h("h1",{},"Gaze calibration"),h("p",{class:"lead"},"Nine dots appear one at a time. Look at each dot, click it, and keep looking until it disappears. Keep your normal sitting position."),h("div",{class:"actions"},h("button",{class:"primary",onclick:guarded(runCalibration)},state.signal?.baseline?"Calibrate again":"Start calibration"),state.signal?.baseline?h("button",{class:"secondary",onclick:()=>go("enroll")},"Continue"):null)); }
async function runCalibration(){
  const overlay=$("calibration"); overlay.hidden=false; overlay.requestFullscreen?.().catch(()=>{});
  try{
    for(let i=0;i<state.config.calibration_points.length;){
      const point=state.config.calibration_points[i];
      const result=await new Promise((resolve)=>{
        const message=h("p",{},`Point ${i+1} of ${state.config.calibration_points.length}. Look at the dot, then click it.`);
        const dot=h("button",{class:"dot","aria-label":`Calibration point ${i+1}`,onclick:async()=>{dot.disabled=true;dot.classList.add("capturing");message.textContent="Keep looking at the dot.";await wait(350);try{await act("calibration/start",{target:point.target});await wait(1100);resolve(await act("calibration/finish"));}catch(e){toast(e.message);resolve(null);}}});
        dot.style.left=`${point.x*100}%`; dot.style.top=`${point.y*100}%`; overlay.replaceChildren(message,dot);
      });
      if(result) i++;
    }
  }finally{overlay.hidden=true; overlay.replaceChildren(); if(document.fullscreenElement) document.exitFullscreen().catch(()=>{});}
  toast("Calibration complete."); await wait(250); go("enroll");
}
function viewEnroll(index=0){
  const poses=state.config.enrollment_poses, pose=poses[index];
  const capture=guarded(async(e)=>{e.target.disabled=true;e.target.textContent="Capturing...";try{await act("enrollment/start",{pose});await wait(1500);await act("enrollment/finish");index+1<poses.length?viewEnroll(index+1):go("scenarios");}catch(error){toast(error.message);viewEnroll(index);}});
  stage(h("h1",{},"Face enrollment"),h("p",{class:"lead"},"Turn your head a little, hold still, and capture. The reference stays in memory and is erased when the server stops or a new session begins."),h("div",{class:"pose"},`${index+1}/${poses.length}  ${pose}`),h("div",{class:"actions"},h("button",{class:"primary",onclick:capture},"Capture pose"),h("button",{class:"secondary",onclick:()=>go("scenarios")},"Skip identity tests")));
}
function viewScenarios(){
  const groups=[...new Set(state.config.scenarios.map((s)=>s.group))];
  stage(h("h1",{},"Guided tests"),h("p",{class:"lead"},"Each test states what to do and scores what P&M detected. Keep this window in front for the whole session. Staged behavior is not the same as real cheating."),h("div",{id:"faceWarning",class:"warning",role:"alert",hidden:true}),h("div",{id:"runner"}),groups.map((group)=>[h("h2",{},group),h("div",{class:"table-wrap"},h("table",{},h("tbody",{},state.config.scenarios.filter((s)=>s.group===group).map(scenarioRow))))]),h("div",{class:"actions"},h("button",{class:"primary",onclick:(e)=>{const ran=Object.values(state.trials).flat().length;if(ran||e.currentTarget.dataset.armed){go("exam");return;}e.currentTarget.dataset.armed="1";e.currentTarget.textContent="Skip all tests and continue";toast("No guided tests have been run. Use Run in each row. Results stay at 0/0 until you do.");}},"Continue to mock exam")));
}
function scenarioRow(s){
  const attempts=state.trials[s.id]||[], latest=attempts.at(-1), blocked=s.needs_enrollment&&!state.signal?.enrolled;
  return h("tr",{},h("td",{},h("strong",{},s.title),s.needs_helper?" (helper needed)":""),h("td",{class:"num"},`${s.seconds}s`),h("td",{},latest?[pill(latest.passed)," ",latest.measured,latest.valid?"":" (excluded)"]:"Not run"),h("td",{},h("button",{class:"secondary",disabled:blocked||!!state.active,title:blocked?"Complete face enrollment first":undefined,onclick:guarded(()=>{if(s.needs_face&&!faceRecent())throw new Error("The camera cannot see your face. Face the camera and check the preview, then press Run.");return runTrial(s);})},latest?"Retry":"Run"),latest?[" ",h("button",{class:"secondary",onclick:guarded(async()=>{const updated=await act("trial/valid",{id:latest.id,valid:!latest.valid});Object.assign(latest,updated);viewScenarios();})},latest.valid?"Exclude":"Include")]:null));
}
function trialTool(s){
  if(s.tool==="editor") return h("textarea",{class:"editor lab-editor","aria-label":"Practice editor"});
  if(s.tool==="paste") return [h("div",{class:"sample"},SAMPLE),h("button",{class:"secondary",onclick:guarded(async()=>{await navigator.clipboard.writeText(SAMPLE);toast("Sample copied.");})},"Copy sample"),h("textarea",{class:"editor lab-editor","aria-label":"Paste the sample here"})];
  if(s.tool==="answer") return h("button",{class:"primary"},"Answer");
  return null;
}
async function runTrial(s){
  state.active=s; await act("trial/start",{scenario:s.id}); state.recording=true; viewScenarios();
  let left=s.seconds; const count=h("div",{class:"count"},String(left));
  const done=async()=>{ if(state.active!==s)return; clearInterval(state.runningTimer); state.recording=false; state.active=null; const result=await act("trial/finish"); (state.trials[s.id]||=[]).push(result); viewScenarios(); };
  $("runner").replaceChildren(h("div",{class:"runner"},h("div",{},h("h2",{},s.title),h("p",{},s.instruction),trialTool(s),h("div",{class:"actions"},h("button",{class:"secondary",onclick:guarded(done)},"End now"))),count));
  bindEditors();
  state.runningTimer=setInterval(()=>{left--;count.textContent=String(Math.max(0,left));if(left<=0) guarded(done)();},1000);
}
function bindEditors(){ document.querySelectorAll(".lab-editor").forEach((editor)=>{ if(editor.dataset.bound)return; editor.dataset.bound="1"; let previous=0; editor.addEventListener("input",(e)=>{const current=editor.value.length,delta=current-previous;previous=current;if(!state.recording||delta===0)return;send({type:"TEXT_CHANGE",added:Math.max(delta,0),removed:Math.max(-delta,0),paste:e.inputType==="insertFromPaste"});});}); }
function viewExam(index=null){
  const questions=state.config.questions;
  if(index===null) return stage(h("h1",{},"Natural mock exam"),h("p",{class:"lead"},`Answer normally for at least ${state.config.min_exam_seconds} seconds. This measures false alarms on honest behavior. Shorter exams are saved but not counted in Results. Answers are not saved.`),h("div",{class:"actions"},h("button",{class:"primary",onclick:guarded(async()=>{await act("exam/start");state.examStart=Date.now();state.recording=true;await act("exam/question",{id:questions[0].id});viewExam(0);})},"Start exam"),h("button",{class:"secondary",onclick:()=>go("finish")},"Skip")));
  const q=questions[index], change=(next)=>guarded(async()=>{await act("exam/question",{id:questions[next].id});viewExam(next);});
  stage(h("div",{id:"faceWarning",class:"warning",role:"alert",hidden:true}),h("h1",{},`Question ${index+1} of ${questions.length}`),h("p",{class:"lead"},`${q.category.replaceAll("_"," ")} · ${q.difficulty}`),h("p",{},q.prompt),q.options.length?q.options.map((o,i)=>h("label",{class:"option"},h("input",{type:"radio",name:`q${q.id}`,onchange:()=>send({type:"MOUSE_CLICK"})}),o)):[h("textarea",{class:"editor lab-editor","aria-label":"Code answer"}),h("div",{class:"actions"},["RUN","COMPILE","SUBMIT"].map((type)=>h("button",{class:"secondary",onclick:()=>send({type})},type[0]+type.slice(1).toLowerCase())))],h("div",{class:"actions"},index?h("button",{class:"secondary",onclick:change(index-1)},"Previous"):null,index<questions.length-1?h("button",{class:"primary",onclick:change(index+1)},"Next"):h("button",{id:"finishExam",class:"primary",onclick:guarded(async(e)=>{const left=examSecondsLeft();if(left>0&&!e.currentTarget.dataset.armed){e.currentTarget.dataset.armed="1";e.currentTarget.textContent="Finish anyway (not counted)";toast(`This exam will not count in Results until ${left} more seconds have passed.`);return;}state.recording=false;clearInterval(state.examTimer);await act("exam/finish");go("finish");})},"Finish exam")),h("p",{id:"examClock",class:"lead"}));
  bindEditors(); clearInterval(state.examTimer); const tick=()=>{const c=$("examClock");if(!c)return clearInterval(state.examTimer);const left=examSecondsLeft();c.textContent=left>0?`${left}s until this exam counts in Results.`:"This exam now counts in Results.";};tick();state.examTimer=setInterval(tick,1000);
}
function examSecondsLeft(){return Math.max(0,Math.ceil(state.config.min_exam_seconds-(Date.now()-(state.examStart||Date.now()))/1000));}
function viewFinish(){
  const trials=Object.values(state.trials).flat();
  stage(h("h1",{},"Finish session"),h("p",{class:"lead"},`${trials.length} test attempts recorded. Finishing stops the camera and adds this session to Results.`),h("div",{class:"actions"},h("button",{class:"secondary",onclick:()=>go("scenarios")},"Back to tests"),h("button",{class:"primary",onclick:guarded(async()=>{await act("finish");stopCamera();state.session=null;state.signal=null;state.lastDistance=undefined;state.fps=0;updateReadouts();toast("Session saved.");go("setup");})},"Finish and save")));
}
const queue={chain:Promise.resolve()};
function send(payload){ if(!state.recording||!state.session)return; queue.chain=queue.chain.then(()=>act("event",payload)).catch(()=>{}); }
let lastMove=0;
document.addEventListener("keydown",(e)=>{if(!e.repeat)send({type:"KEYBOARD_ACTIVE"});});
document.addEventListener("click",()=>send({type:"MOUSE_CLICK"}));
document.addEventListener("mousemove",()=>{const now=performance.now();if(now-lastMove>250){lastMove=now;send({type:"MOUSE_MOVE"});}});
document.addEventListener("visibilitychange",()=>send({type:document.hidden?"TAB_HIDDEN":"TAB_VISIBLE"}));
window.addEventListener("blur",()=>send({type:"WINDOW_BLUR"}));window.addEventListener("focus",()=>send({type:"WINDOW_FOCUS"}));
document.addEventListener("fullscreenchange",()=>{if(!document.fullscreenElement)send({type:"FULLSCREEN_EXIT"});});
$("noteForm").addEventListener("submit",guarded(async(e)=>{e.preventDefault();await act("note",{text:$("noteText").value});$("noteText").value="";toast("Note added.");}));
window.addEventListener("beforeunload",(e)=>{if(state.session)e.preventDefault();});

document.querySelectorAll(".tab").forEach((tab)=>tab.addEventListener("click",guarded(async()=>{document.querySelectorAll(".tab").forEach((t)=>t.classList.toggle("active",t===tab));for(const id of ["run","replay","results"]) $(id).hidden=id!==tab.dataset.tab; if(tab.dataset.tab==="replay") await viewReplay(); if(tab.dataset.tab==="results") await viewResults();})));
async function viewReplay(){
  const sessions=await api("/api/sessions"), picker=h("select",{id:"sessionPick","aria-label":"Session",onchange:guarded(()=>loadReplay(picker.value))},sessions.map((s)=>h("option",{value:s.id},`${s.metadata.participant_id} · ${new Date(s.created_at*1000).toLocaleString()} · ${s.status}`)));
  $("replay").replaceChildren(h("div",{},h("h1",{},"Session replay"),sessions.length?[h("p",{class:"lead"},"Compare what each test expected with what P&M detected."),picker,h("div",{id:"replayBody"})]:h("p",{class:"lead"},"No sessions yet. Run one to see its timeline.")));
  if(sessions.length) await loadReplay(sessions[0].id);
}
function evidenceView(e){
  if(!e) return null;
  const part=(title,items)=>items.length?[h("strong",{},title),h("ul",{},items.map((i)=>h("li",{},i)))]:[];
  return h("div",{class:"evidence"},part("Evidence for",e.supports),part("Evidence against",e.against.length?e.against:["None recorded. This does not make the flag proof."]),part("What P&M cannot know",e.limits),part("What would change this",e.what_if));
}
async function loadReplay(id){
  const r=await api(`/api/sessions/${id}`), canvas=h("canvas",{class:"timeline","aria-label":"Session timeline"});
  $("replayBody").replaceChildren(h("h2",{},"Timeline"),canvas,h("h2",{},"Tests"),h("div",{class:"table-wrap"},h("table",{},h("thead",{},h("tr",{},["Test","Result","Measured","Required"].map((x)=>h("th",{},x)))),h("tbody",{},r.trials.map((t)=>h("tr",{},h("td",{},t.scenario),h("td",{},pill(t.passed),t.valid?"":" excluded"),h("td",{},t.measured),h("td",{},t.required)))))),h("h2",{},"Review events"),h("div",{class:"table-wrap"},h("table",{},h("tbody",{},r.reviews.length?r.reviews.map((x)=>h("tr",{},h("td",{class:"num"},`${(x.t-r.created_at).toFixed(1)}s`),h("td",{},x.category),h("td",{},x.description,evidenceView(x.evidence)))):h("tr",{},h("td",{},"No review events."))))),h("div",{class:"actions"},h("button",{class:"danger",onclick:(e)=>{if(e.target.dataset.armed){guarded(async()=>{await api(`/api/sessions/${id}`,undefined,"DELETE");toast("Session deleted.");await viewReplay();})();}else{e.target.dataset.armed="1";e.target.textContent="Confirm permanent delete";}}},"Delete session")));
  drawTimeline(canvas,r);
}
function drawTimeline(canvas,r){
  const box=canvas.getBoundingClientRect(), ratio=devicePixelRatio||1; canvas.width=box.width*ratio; canvas.height=box.height*ratio;
  const c=canvas.getContext("2d"), css=getComputedStyle(document.documentElement), color=(n)=>css.getPropertyValue(n).trim(); c.scale(ratio,ratio);
  const start=r.samples[0]?.t??r.created_at, end=Math.max(r.samples.at(-1)?.t??start+1,start+1), left=92, width=box.width-left-14, x=(t)=>left+(t-start)/(end-start)*width;
  const lanes=["Tests","Gaze","Faces","Engine","Reviews"], laneY=(i)=>14+i*48; c.font="11px ui-monospace, Menlo, monospace"; c.textBaseline="middle";
  lanes.forEach((l,i)=>{c.fillStyle=color("--muted");c.fillText(l,8,laneY(i)+14);c.fillStyle=color("--bg");c.fillRect(left,laneY(i),width,28);});
  r.trials.forEach((t)=>{c.fillStyle=t.passed===true?color("--good"):t.passed===false?color("--bad"):color("--warn");c.fillRect(x(t.start),laneY(0),Math.max(2,x(t.end)-x(t.start)),28);});
  r.samples.forEach((s,i)=>{const n=r.samples[i+1]?.t??s.t+.1,w=Math.max(1,x(n)-x(s.t));c.fillStyle=s.gaze==="SCREEN"?color("--accent"):s.gaze==="UNKNOWN"?color("--muted"):color("--warn");c.fillRect(x(s.t),laneY(1),w,28);c.fillStyle=s.faces===1?color("--accent"):s.faces===0?color("--muted"):color("--bad");c.fillRect(x(s.t),laneY(2),w,28);c.fillStyle=s.state==="POTENTIAL_ANOMALY"?color("--bad"):["LOOKING_AWAY","THINKING"].includes(s.state)?color("--warn"):color("--accent");c.fillRect(x(s.t),laneY(3),w,28);});
  c.fillStyle=color("--bad");r.reviews.forEach((v)=>c.fillRect(x(v.t)-1.5,laneY(4),3,28));c.fillStyle=color("--muted");c.fillText("0s",left,laneY(5)+4);const label=`${Math.round(end-start)}s`;c.fillText(label,left+width-c.measureText(label).width,laneY(5)+4);
}
async function viewResults(){
  const d=await api("/api/results"), pct=(v)=>v===null?"-":`${Math.round(v*100)}%`, spread=(s)=>s?`${s.median.toFixed(3)} (${s.min.toFixed(3)}-${s.max.toFixed(3)}, n=${s.n})`:"No data";
  $("results").replaceChildren(h("div",{},h("h1",{},"Results"),h("p",{class:"lead"},"Calculated only from completed, consented live-camera sessions."),d.participants<d.target_participants?h("div",{class:"notice"},h("strong",{},`Preliminary: ${d.participants} of ${d.target_participants} participants. `),"Do not quote these as P&M's accuracy yet."):null,
    h("div",{class:"metrics"},[[d.participants,"Participants"],[d.sessions,"Sessions"],[d.valid_trials,"Valid attempts"],[d.natural_exam.reviews_per_30_min===null?"-":d.natural_exam.reviews_per_30_min.toFixed(1),"False-alarm candidates per honest 30 min"]].map(([v,l])=>h("div",{},h("b",{},String(v)),h("span",{},l)))),
    h("h2",{},"Scenario results"),h("div",{class:"table-wrap"},h("table",{},h("thead",{},h("tr",{},["Test","Group","Passed","Rate","95% range","People"].map((x)=>h("th",{},x)))),h("tbody",{},d.scenarios.map((s)=>h("tr",{},h("td",{},s.title),h("td",{},s.group),h("td",{class:"num"},`${s.passed}/${s.total}`),h("td",{class:"num"},pct(s.rate)),h("td",{class:"num"},s.low===null?"-":`${pct(s.low)}-${pct(s.high)}`),h("td",{class:"num"},String(s.participants))))))),
    h("h2",{},"Identity distance"),h("div",{class:"table-wrap"},h("table",{},h("tbody",{},h("tr",{},h("td",{},"Same person"),h("td",{class:"num"},spread(d.identity.genuine))),h("tr",{},h("td",{},"Different person"),h("td",{class:"num"},spread(d.identity.different)))))),
    h("h2",{},"By participant"),h("div",{class:"table-wrap"},h("table",{},h("tbody",{},d.per_participant.length?d.per_participant.map((p)=>h("tr",{},h("td",{},p.participant_id),h("td",{class:"num"},`${p.passed}/${p.total}`),h("td",{class:"num"},pct(p.passed/p.total)))):h("tr",{},h("td",{},"No completed sessions yet.")))))));
}
guarded(async()=>{state.config=await api("/api/config");updateReadouts();render();})();
