const $ = id => document.getElementById(id);
const icons = JSON.parse($('icons').textContent);
const player = $('player');
let clip, session, version = 0;

function lock(busy) {
  for (const id of ['upload','clean','speech','record','analyze']) $(id).disabled = busy;
  $('analyze').disabled = busy || !clip;
}

function reset() {
  version++;
  player.pause();
  $('pdf').hidden = true;
  $('text').textContent = $('timeline').textContent = '';
  $('mode').textContent = 'MODEL CONFIDENCE';
  $('winner').textContent = 'Waiting for audio';
  for (const bar of document.querySelectorAll('.score i')) bar.style.width = '0';
  for (const value of document.querySelectorAll('.score b')) value.textContent = '—';
}

function selectClip(blob, name) {
  reset();
  if (player.src) URL.revokeObjectURL(player.src);
  clip = blob;
  player.src = URL.createObjectURL(blob);
  player.hidden = false;
  $('source').textContent = name;
  $('status').textContent = 'Ready to analyze.';
  lock(false);
}

function show(data, preview) {
  $('mode').textContent = preview ? 'LIVE ESTIMATE' : 'MODEL CONFIDENCE';
  $('winner').textContent = icons[data.emotion]+' '+data.emotion+' · '+data.confidence+'%';
  for (const [name, score] of Object.entries(data.probabilities)) {
    $('bar-'+name).style.width = score+'%';
    $('value-'+name).textContent = score+'%';
  }
  if (preview) return;
  $('pdf').href = '/report/'+data.id;
  $('pdf').hidden = false;
  $('text').textContent = data.text || '';
  for (const item of data.timeline) {
    const button = document.createElement('button');
    button.className = 'soft';
    button.textContent = item.start+'–'+item.end+'s '+icons[item.emotion]+' '+item.emotion+
      (item.confidence === null ? '' : ' '+item.confidence+'%');
    button.onclick = () => { player.currentTime = item.start; player.play(); };
    $('timeline').append(button);
  }
}

async function analyze(blob, preview=false) {
  if (!preview) {
    reset();
    lock(true);
    $('status').textContent = 'Analyzing audio…';
  }
  const token = version;
  const form = new FormData();
  form.append('file', blob, blob.name || 'recording.wav');
  form.append('clean', $('clean').checked);
  form.append('speech', $('speech').checked);
  form.append('preview', preview);
  try {
    const response = await fetch('/detector', {method:'POST', body:form});
    if (response.status === 413) throw Error('Choose a file under 25 MB.');
    const data = await response.json();
    if (token !== version) return;
    if (!response.ok) throw Error(data.error);
    show(data, preview);
    $('status').textContent = preview ? 'Recording…' : 'Saved to prediction history.';
  } catch (error) {
    if (token === version) {
      if (preview) reset();
      $('status').textContent = error.message;
    }
  } finally {
    if (!preview) lock(false);
  }
}

// Encode mono PCM so every preview is independently decodable.
function wav(chunks, rate) {
  const size = chunks.reduce((n,c) => n+c.length*2, 0);
  const view = new DataView(new ArrayBuffer(44+size));
  const write = (pos,str) => [...str].forEach((c,i)=>view.setUint8(pos+i,c.charCodeAt(0)));
  write(0,'RIFF'); write(8,'WAVEfmt '); write(36,'data');
  for (const [pos,n] of [[4,size+36],[16,16],[24,rate],[28,rate*2],[40,size]])
    view.setUint32(pos,n,true);
  for (const [pos,n] of [[20,1],[22,1],[32,2],[34,16]]) view.setUint16(pos,n,true);
  let offset = 44;
  for (const chunk of chunks) for (const sample of chunk) {
    view.setInt16(offset,32767*Math.max(-1,Math.min(1,sample)),true);
    offset += 2;
  }
  return new Blob([view.buffer], {type:'audio/wav'});
}

function draw(samples) {
  const ctx = $('scope').getContext('2d');
  ctx.clearRect(0,0,640,124);
  ctx.fillStyle = '#70ede2';
  for (let i=0;i<80;i++) {
    const h = Math.min(60,2+Math.abs(samples?.[i*32] || 0)*350);
    ctx.fillRect(i*8,62-h,4,h*2);
  }
}
draw();

function release(s) {
  s.stream?.getTracks().forEach(track=>track.stop());
  s.node?.disconnect();
  s.context?.close();
}

function stop() {
  const s = session;
  if (!s) return;
  session = null;
  release(s);
  $('record').textContent = '● Start recording';
  selectClip(wav(s.chunks,s.rate), 'Microphone recording');
  analyze(clip);
}

$('record').onclick = async () => {
  if (session) return stop();
  lock(true);
  player.pause();
  const s = {chunks:[], count:0, next:3};
  try {
    s.context = new AudioContext();
    await s.context.resume();
    s.stream = await navigator.mediaDevices.getUserMedia({audio:true});
    s.rate = s.context.sampleRate;
    s.node = s.context.createScriptProcessor(4096,1,1);
    s.context.createMediaStreamSource(s.stream).connect(s.node);
    s.node.connect(s.context.destination);
    reset();
    session = s;
    player.hidden = true;
    $('source').textContent = '';
    $('clock').textContent = '00:00';
    $('record').disabled = false;
    $('record').textContent = '■ Stop & analyze';
    $('status').textContent = 'Recording…';
    s.stream.getAudioTracks()[0].onended = () => { if (session === s) stop(); };
    s.node.onaudioprocess = event => {
      if (session !== s) return;
      const block = event.inputBuffer.getChannelData(0).slice(0,120*s.rate-s.count);
      s.chunks.push(block);
      s.count += block.length;
      draw(block);
      const seconds = Math.floor(s.count/s.rate);
      $('clock').textContent = new Date(seconds*1000).toISOString().slice(14,19);
      if (seconds >= 120) return stop();
      if (seconds >= s.next && !s.pending) {
        s.next = seconds+3;
        s.pending = true;
        analyze(wav(s.chunks.slice(-Math.ceil(3*s.rate/4096)),s.rate),true)
          .finally(()=>s.pending=false);
      }
    };
  } catch {
    release(s);
    session = null;
    lock(false);
    $('status').textContent = 'Check microphone permission and use HTTPS or localhost.';
  }
};
$('upload').onclick = () => $('file').click();
$('file').onchange = () => {
  const file = $('file').files[0];
  if (!file) return;
  selectClip(file,file.name);
  draw();
  $('clock').textContent = '00:00';
  $('file').value = '';
};
$('analyze').onclick = () => analyze(clip);
