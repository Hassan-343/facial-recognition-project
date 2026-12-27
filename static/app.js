const img = $('#img')[0], vid = $('#vid')[0], cv = $('#overlay')[0], ctx = cv.getContext('2d');
let mode = 'image', stream, ws, timeline = [], shown = [], url;

const say = (text, type = 'danger') =>
  $('#msg').attr('class', 'alert alert-' + type).text(text);
const clearMsg = () => $('#msg').addClass('d-none');
const fail = x => say(x.status === 0 ? 'Server is not running. Start it with: uvicorn app:app'
  : (x.responseJSON?.detail || 'Request failed. Check the server terminal.'));
const post = (path, data) =>
  $.ajax({ url: path, method: 'POST', data, processData: false, contentType: false }).fail(fail);

function draw(faces, w, h, smooth) {
  cv.width = w; cv.height = h;
  // move each box part of the way from its previous position
  shown = faces.map(f => {
    const old = smooth && shown.find(o => Math.hypot(o.box[0] - f.box[0], o.box[1] - f.box[1]) < f.box[2] / 2);
    return old ? { ...f, box: f.box.map((v, i) => old.box[i] + (v - old.box[i]) * 0.5) } : f;
  });
  ctx.lineWidth = Math.max(2, w / 300);
  const size = Math.max(14, w / 45);
  ctx.font = `bold ${size}px sans-serif`;
  for (const f of shown) {
    const [x, y, bw, bh] = f.box, color = f.name === 'Unknown' ? '#d63333' : '#0a8f5b';
    const label = f.name + (f.distance === null ? '' : ` (${f.distance})`);
    ctx.strokeStyle = ctx.fillStyle = color;
    ctx.strokeRect(x, y, bw, bh);
    const top = Math.max(y - size - 6, 0);
    ctx.fillRect(x, top, ctx.measureText(label).width + 8, size + 6);
    ctx.fillStyle = '#fff';
    ctx.fillText(label, x + 4, top + size);
  }
}

function grab() {
  const c = document.createElement('canvas');
  c.width = vid.videoWidth; c.height = vid.videoHeight;
  c.getContext('2d').drawImage(vid, 0, 0);
  return new Promise(done => c.toBlob(done, 'image/jpeg', 0.8));
}

async function openCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
  } catch (e) {
    say('Camera is blocked or unavailable. Allow camera access and close other apps using it.');
    return false;
  }
  vid.srcObject = stream;
  await vid.play();
  $('#vid').removeClass('d-none');
  return true;
}

function stopAll() {
  if (ws) { ws.onclose = null; ws.close(); ws = null; }
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  vid.pause(); vid.srcObject = null; vid.removeAttribute('src'); vid.controls = false;
  $('#img, #vid').addClass('d-none');
  timeline = []; shown = []; cv.width = cv.width; $('#stats').text('');
}

$('.mode').on('click', function () {
  stopAll(); clearMsg();
  mode = $(this).data('mode');
  $('.mode').removeClass('active'); $(this).addClass('active');
  $('#file').val('').attr('accept', mode + '/*').toggleClass('d-none', !['image', 'video'].includes(mode));
  $('#everyBox').toggleClass('d-none', !['video', 'webcam'].includes(mode));
  $('#start, #stop').toggleClass('d-none', mode !== 'webcam');
  $('#people').toggleClass('d-none', mode !== 'people');
  if (mode === 'people') loadGallery();
});

$('#file').on('change', function () {
  const file = this.files[0];
  if (!file) return;
  stopAll(); clearMsg();
  if (url) URL.revokeObjectURL(url);
  url = URL.createObjectURL(file);
  const data = new FormData();
  data.append('file', file);
  if (mode === 'image') {
    img.onload = () => post('/api/image', data).done(r => {
      draw(r.faces, img.naturalWidth, img.naturalHeight);
      $('#stats').text(`Latency: ${r.latency_ms} ms`);
      if (!r.faces.length) say('No face found in this image.', 'warning');
    });
    img.src = url; $('#img').removeClass('d-none');
  } else {
    data.append('every', $('#every').val());
    say('Processing video, please wait…', 'info');
    post('/api/video', data).done(r => {
      clearMsg();
      timeline = r.frames;
      if (!timeline.some(f => f.faces.length)) say('No face found in this video.', 'warning');
      $('#stats').text(`Processing speed: ${r.processing_fps} FPS`);
      vid.src = url; vid.controls = true; $('#vid').removeClass('d-none'); vid.play();
      requestAnimationFrame(playback);
    });
  }
});

function playback() {
  if (mode !== 'video' || !timeline.length) return;
  let cur = timeline[0];
  for (const f of timeline) { if (f.t > vid.currentTime) break; cur = f; }
  if (vid.videoWidth) draw(cur.faces, vid.videoWidth, vid.videoHeight, true);
  requestAnimationFrame(playback);
}

$('#start').on('click', async () => {
  stopAll(); clearMsg();
  if (!await openCamera()) return;
  ws = new WebSocket(`ws://${location.host}/ws?every=${$('#every').val()}`);
  let last = performance.now();
  const send = async () => {
    const blob = await grab();
    if (ws?.readyState === 1) ws.send(blob);
  };
  ws.onopen = send;
  ws.onmessage = e => {
    const r = JSON.parse(e.data), now = performance.now();
    draw(r.faces, vid.videoWidth, vid.videoHeight, true);
    $('#stats').text(`${(1000 / (now - last)).toFixed(1)} FPS, model latency ${r.latency_ms} ms`);
    last = now;
    if (r.faces.length) clearMsg(); else say('No face found.', 'warning');
    setTimeout(send, 30);
  };
  ws.onclose = () => say('Connection to the server was lost. Is it still running?');
});
$('#stop').on('click', stopAll);

function loadGallery() {
  $.getJSON('/api/gallery').fail(fail).done(people => {
    $('#list').empty();
    if ($.isEmptyObject(people)) $('#list').append($('<li class="list-group-item">').text('No one yet. Enrol a person above.'));
    $.each(people, (name, count) => {
      const btn = $('<button class="btn btn-sm btn-outline-danger">Remove</button>').on('click', () =>
        $.ajax({ url: '/api/gallery/' + encodeURIComponent(name), method: 'DELETE' }).done(loadGallery).fail(fail));
      $('#list').append($('<li class="list-group-item d-flex justify-content-between">')
        .append($('<span>').text(`${name}: ${count} photo(s)`), btn));
    });
  });
}

function enrol(files) {
  const data = new FormData();
  data.append('name', $('#name').val());
  files.forEach((f, i) => data.append('files', f, `p${i}.jpg`));
  post('/api/enroll', data).done(r => { say(`Enrolled ${r.added} photo(s).`, 'success'); loadGallery(); });
}
$('#enroll').on('click', () => {
  const files = [...$('#photos')[0].files];
  files.length ? enrol(files) : say('Choose at least one photo.');
});
$('#snap').on('click', async () => {
  if (!$('#name').val().trim()) return say('Enter a name first.');
  if (!await openCamera()) return;
  say('Look at the camera and turn your head slightly. Taking 5 photos.', 'info');
  const shots = [];
  for (let i = 0; i < 5; i++) {
    await new Promise(r => setTimeout(r, 800));
    if (!stream) return;
    shots.push(await grab());
  }
  stopAll(); enrol(shots);
});
