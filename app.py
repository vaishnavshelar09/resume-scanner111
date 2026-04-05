"""
AI Resume Screener — Robotics Job
Extracts text from uploaded resume images using OCR,
matches keywords against a robotics JD, and ranks candidates.
"""

from flask import Flask, request, jsonify, render_template_string
import pytesseract
from PIL import Image
import io, re, os, math
from collections import Counter

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB

# ── Robotics Job Description & Keywords ──────────────────────────────────────

JOB_TITLE = "Robotics Engineer"

JOB_DESCRIPTION = """
We are hiring a Robotics Engineer to design, build, and program autonomous
robotic systems. You will work on mechanical design, embedded software,
and AI/ML perception pipelines in a collaborative R&D environment.

Responsibilities:
- Design and develop robotic systems (arms, mobile robots, drones)
- Write firmware and control software in C++, Python, and ROS/ROS2
- Implement SLAM, path planning, and computer vision algorithms
- Perform sensor integration (LiDAR, IMU, cameras, encoders)
- Conduct simulation testing in Gazebo, Webots, or Isaac Sim
- Collaborate with mechanical and electrical engineering teams
- Write technical documentation and present results

Requirements:
- B.E./B.Tech or M.Tech in Robotics, Mechatronics, or related field
- Proficiency in C++, Python
- Experience with ROS / ROS2
- Knowledge of SLAM, path planning, kinematics, dynamics
- Sensor fusion (LiDAR, IMU, camera)
- Machine learning / deep learning basics (TensorFlow, PyTorch)
- PCB design and embedded systems
- Git version control
"""

# Weighted keyword map: keyword → weight (1–3)
KEYWORDS = {
    # Core robotics
    "robotics": 3, "robot": 3, "autonomous": 3, "automation": 2,
    "mechatronics": 3, "ros": 3, "ros2": 3,
    # Programming
    "python": 3, "c++": 3, "cpp": 2, "embedded": 2, "firmware": 2,
    # Algorithms
    "slam": 3, "path planning": 3, "kinematics": 3, "dynamics": 2,
    "motion planning": 3, "navigation": 2, "localization": 2,
    "mapping": 2, "odometry": 2,
    # Perception
    "computer vision": 3, "opencv": 3, "lidar": 3, "imu": 2,
    "sensor fusion": 3, "point cloud": 2, "depth camera": 2,
    "camera calibration": 2, "object detection": 2,
    # AI / ML
    "machine learning": 2, "deep learning": 2, "tensorflow": 2,
    "pytorch": 2, "neural network": 2, "ai": 2,
    # Simulation
    "gazebo": 3, "webots": 2, "isaac": 2, "simulation": 2,
    # Hardware
    "pcb": 2, "arduino": 2, "raspberry pi": 2, "actuator": 2,
    "servo": 2, "encoder": 2, "motor": 2, "drone": 2, "arm": 2,
    # Tools
    "git": 2, "linux": 2, "matlab": 2, "solidworks": 1,
    "autocad": 1, "catia": 1, "ansys": 1,
    # Soft / education
    "robotics engineer": 3, "mechatronics": 3,
    "b.e": 1, "b.tech": 1, "m.tech": 2, "bachelor": 1, "master": 2,
    "project": 1, "internship": 1, "research": 1,
}

TOTAL_POSSIBLE = sum(KEYWORDS.values())


# ── Helpers ───────────────────────────────────────────────────────────────────

def extract_text_from_image(image_bytes: bytes) -> str:
    """Run Tesseract OCR on an image and return extracted text."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    # Upscale small images for better OCR accuracy
    w, h = img.size
    if max(w, h) < 1200:
        scale = 1200 / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    return pytesseract.image_to_string(img, config="--psm 3")


def analyze_resume(text: str, filename: str) -> dict:
    """Score a resume text against the robotics keyword list."""
    text_lower = text.lower()
    matched = {}
    weighted_score = 0

    for kw, weight in KEYWORDS.items():
        # Use word-boundary aware search for single words, substring for phrases
        if " " in kw:
            found = kw in text_lower
        else:
            found = bool(re.search(r"\b" + re.escape(kw) + r"\b", text_lower))
        if found:
            matched[kw] = weight
            weighted_score += weight

    # Normalize to 0–100
    score = min(100, round((weighted_score / TOTAL_POSSIBLE) * 100 * 2.2))

    # Category breakdown
    categories = {
        "Programming": ["python", "c++", "cpp", "embedded", "firmware"],
        "Robotics Core": ["robotics", "robot", "ros", "ros2", "autonomous", "mechatronics"],
        "Algorithms": ["slam", "path planning", "kinematics", "dynamics", "motion planning", "navigation"],
        "Perception & Sensors": ["computer vision", "opencv", "lidar", "imu", "sensor fusion", "camera calibration"],
        "AI / ML": ["machine learning", "deep learning", "tensorflow", "pytorch", "neural network"],
        "Simulation & Tools": ["gazebo", "webots", "isaac", "git", "linux", "matlab"],
    }
    cat_scores = {}
    for cat, kws in categories.items():
        cat_total = sum(KEYWORDS[k] for k in kws if k in KEYWORDS)
        cat_hit = sum(KEYWORDS[k] for k in kws if k in matched)
        pct = min(100, round((cat_hit / cat_total) * 100 * 2)) if cat_total else 0
        cat_scores[cat] = pct

    # Recommendation
    if score >= 65:
        rec = ("Strong Match", "#0F6E56", "#E1F5EE")
    elif score >= 40:
        rec = ("Potential", "#854F0B", "#FAEEDA")
    else:
        rec = ("Weak Match", "#A32D2D", "#FCEBEB")

    # Extract probable name (first non-empty line that looks like a name)
    name = "Unknown"
    for line in text.split("\n"):
        line = line.strip()
        if 2 <= len(line.split()) <= 4 and re.match(r"^[A-Za-z\s\.\-]+$", line):
            name = line
            break

    return {
        "filename": filename,
        "name": name,
        "score": score,
        "matched_keywords": list(matched.keys()),
        "matched_count": len(matched),
        "category_scores": cat_scores,
        "recommendation": rec[0],
        "rec_color": rec[1],
        "rec_bg": rec[2],
        "text_preview": text[:300].replace("\n", " ").strip(),
    }


# ── HTML Template ─────────────────────────────────────────────────────────────

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Robotics Resume Screener</title>
<link href="https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Sora:wght@400;500;600;700&display=swap" rel="stylesheet"/>
<style>
:root{
  --bg:#0B0F14;--surface:#131920;--surface2:#1A2130;--border:#243044;
  --teal:#00D4AA;--teal-dim:#0F6E56;--amber:#F0A020;--red:#E24B4A;
  --text:#E8EEF4;--muted:#6B7B8F;--mono:DM Mono,monospace;--sans:Sora,sans-serif;
}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--text);font-family:var(--sans);min-height:100vh}

/* grid background */
body::before{content:'';position:fixed;inset:0;
  background-image:linear-gradient(var(--border) 1px,transparent 1px),
    linear-gradient(90deg,var(--border) 1px,transparent 1px);
  background-size:40px 40px;opacity:.35;pointer-events:none;z-index:0}

.wrap{position:relative;z-index:1;max-width:1100px;margin:0 auto;padding:32px 20px}

/* header */
header{display:flex;align-items:center;gap:16px;margin-bottom:40px}
.logo{width:48px;height:48px;background:var(--teal);border-radius:10px;
  display:flex;align-items:center;justify-content:center;flex-shrink:0}
.logo svg{width:26px;height:26px;fill:var(--bg)}
header h1{font-size:26px;font-weight:700;color:var(--text)}
header p{font-size:13px;color:var(--muted);margin-top:2px}
.badge{display:inline-block;padding:3px 10px;border-radius:4px;
  font-size:11px;font-weight:600;font-family:var(--mono);
  background:#0F6E56;color:#00D4AA;letter-spacing:.05em}

/* layout */
.grid{display:grid;grid-template-columns:340px 1fr;gap:24px;align-items:start}
@media(max-width:800px){.grid{grid-template-columns:1fr}}

/* cards */
.card{background:var(--surface);border:1px solid var(--border);
  border-radius:12px;padding:24px}
.card h2{font-size:13px;font-weight:600;color:var(--muted);
  text-transform:uppercase;letter-spacing:.08em;margin-bottom:16px}

/* JD keywords */
.kw-cloud{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:20px}
.kw{padding:4px 10px;border-radius:4px;font-size:12px;font-family:var(--mono);
  border:1px solid;cursor:default;transition:opacity .15s}
.kw-3{border-color:#00D4AA;color:#00D4AA;background:rgba(0,212,170,.08)}
.kw-2{border-color:#F0A020;color:#F0A020;background:rgba(240,160,32,.08)}
.kw-1{border-color:#6B7B8F;color:#6B7B8F;background:rgba(107,123,143,.08)}
.kw-legend{display:flex;gap:14px;margin-bottom:16px;flex-wrap:wrap}
.kw-legend span{font-size:11px;color:var(--muted);font-family:var(--mono);
  display:flex;align-items:center;gap:5px}
.kw-legend span::before{content:'';width:8px;height:8px;border-radius:2px;flex-shrink:0}
.leg-high::before{background:#00D4AA}.leg-mid::before{background:#F0A020}
.leg-low::before{background:#6B7B8F}

/* upload */
.drop{border:2px dashed var(--border);border-radius:10px;
  padding:36px 20px;text-align:center;cursor:pointer;transition:border-color .2s,background .2s}
.drop:hover,.drop.over{border-color:var(--teal);background:rgba(0,212,170,.05)}
.drop p{font-size:14px;color:var(--muted);line-height:1.6}
.drop strong{color:var(--teal)}
.drop input{display:none}

.file-list{margin-top:14px;display:flex;flex-direction:column;gap:8px}
.fi{display:flex;align-items:center;gap:10px;padding:8px 12px;
  background:var(--surface2);border-radius:8px;font-size:13px}
.fi-name{flex:1;color:var(--text);font-family:var(--mono);white-space:nowrap;
  overflow:hidden;text-overflow:ellipsis}
.fi-size{color:var(--muted);font-size:11px;flex-shrink:0}
.fi-rm{background:none;border:none;cursor:pointer;color:var(--muted);
  font-size:16px;padding:0 2px;line-height:1}
.fi-rm:hover{color:var(--red)}

.btn{width:100%;padding:12px;border-radius:8px;border:none;
  font-family:var(--sans);font-size:14px;font-weight:600;cursor:pointer;
  transition:all .15s;margin-top:16px}
.btn-run{background:var(--teal);color:var(--bg)}
.btn-run:hover{background:#00B896}
.btn-run:disabled{background:#0F6E56;color:#243044;cursor:not-allowed}

/* progress */
.prog-wrap{height:4px;background:var(--surface2);border-radius:4px;
  overflow:hidden;margin-top:12px;display:none}
.prog{height:100%;background:var(--teal);border-radius:4px;transition:width .3s}
.status{font-size:12px;color:var(--muted);margin-top:6px;min-height:16px;
  font-family:var(--mono)}

/* results */
.results-header{display:flex;align-items:center;justify-content:space-between;
  margin-bottom:16px;flex-wrap:wrap;gap:8px}
.results-title{font-size:18px;font-weight:600}
.results-meta{font-size:12px;color:var(--muted);font-family:var(--mono)}

.r-card{background:var(--surface);border:1px solid var(--border);
  border-radius:12px;overflow:hidden;margin-bottom:14px;
  transition:border-color .2s}
.r-card:hover{border-color:#2D4060}
.r-card.top-pick{border-color:var(--teal)}

.r-header{display:flex;align-items:center;gap:14px;padding:16px 20px;cursor:pointer}
.r-header:hover .r-arrow{opacity:1}

.rank-dot{width:32px;height:32px;border-radius:50%;display:flex;
  align-items:center;justify-content:center;font-size:13px;font-weight:700;
  flex-shrink:0;font-family:var(--mono)}
.rd-1{background:#0F6E56;color:#00D4AA}
.rd-2{background:#185FA5;color:#85B7EB}
.rd-3{background:#633806;color:#F0A020}
.rd-n{background:var(--surface2);color:var(--muted)}

.r-info{flex:1;min-width:0}
.r-name{font-size:15px;font-weight:600;color:var(--text)}
.r-file{font-size:12px;color:var(--muted);font-family:var(--mono);
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis}

.r-score{font-size:24px;font-weight:700;color:var(--teal);
  font-family:var(--mono);flex-shrink:0}
.r-score.mid{color:var(--amber)}
.r-score.low{color:var(--red)}

.r-rec{padding:4px 12px;border-radius:20px;font-size:12px;
  font-weight:600;flex-shrink:0}

.r-arrow{opacity:.4;font-size:12px;color:var(--muted);transition:all .2s;flex-shrink:0}
.r-arrow.open{opacity:1;transform:rotate(180deg)}

/* expandable body */
.r-body{max-height:0;overflow:hidden;transition:max-height .35s ease}
.r-body.open{max-height:700px}
.r-inner{padding:0 20px 20px;border-top:1px solid var(--border)}

.cat-row{display:flex;align-items:center;gap:12px;margin:10px 0}
.cat-label{font-size:12px;color:var(--muted);width:160px;flex-shrink:0}
.cat-track{flex:1;height:6px;background:var(--surface2);border-radius:4px;overflow:hidden}
.cat-fill{height:100%;border-radius:4px;transition:width .5s}
.cat-val{font-size:12px;font-family:var(--mono);color:var(--text);width:36px;text-align:right}

.kw-matched{display:flex;flex-wrap:wrap;gap:5px;margin-top:14px}
.kw-match{padding:3px 8px;border-radius:4px;font-size:11px;
  font-family:var(--mono);background:rgba(0,212,170,.12);
  color:#00D4AA;border:1px solid rgba(0,212,170,.25)}

.preview-text{font-size:12px;color:var(--muted);font-family:var(--mono);
  line-height:1.6;margin-top:14px;padding:12px;background:var(--surface2);
  border-radius:8px;white-space:pre-wrap;word-break:break-word}

.empty-state{text-align:center;padding:60px 20px;color:var(--muted);font-size:14px}
.empty-state .icon{font-size:40px;display:block;margin-bottom:12px}

/* top badge */
.top-badge{font-size:10px;font-weight:700;font-family:var(--mono);
  background:var(--teal);color:var(--bg);padding:2px 7px;border-radius:3px;
  margin-left:8px;vertical-align:middle}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="logo">
      <svg viewBox="0 0 24 24"><path d="M12 2a2 2 0 0 1 2 2c0 .74-.4 1.39-1 1.73V7h1a7 7 0 0 1 7 7h1a1 1 0 0 1 1 1v3a1 1 0 0 1-1 1h-1v1a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-1H2a1 1 0 0 1-1-1v-3a1 1 0 0 1 1-1h1a7 7 0 0 1 7-7h1V5.73c-.6-.34-1-.99-1-1.73a2 2 0 0 1 2-2zm-5 9a1 1 0 1 0 0 2 1 1 0 0 0 0-2zm10 0a1 1 0 1 0 0 2 1 1 0 0 0 0-2z"/></svg>
    </div>
    <div>
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
        <h1>Robotics Resume Screener</h1>
        <span class="badge">AI-POWERED</span>
      </div>
      <p>Upload up to 4 resume images · keyword OCR extraction · ranked results</p>
    </div>
  </header>

  <div class="grid">
    <!-- LEFT PANEL -->
    <div>
      <div class="card" style="margin-bottom:20px">
        <h2>Robotics JD — keywords</h2>
        <div class="kw-legend">
          <span class="leg-high">High priority (×3)</span>
          <span class="leg-mid">Medium (×2)</span>
          <span class="leg-low">Nice to have (×1)</span>
        </div>
        <div class="kw-cloud" id="kwCloud"></div>
      </div>

      <div class="card">
        <h2>Upload resumes (max 4 images)</h2>
        <div class="drop" id="drop">
          <input type="file" id="fileInput" accept="image/*" multiple/>
          <p>Drag &amp; drop resume images here<br/>or <strong onclick="document.getElementById('fileInput').click()">browse files</strong></p>
          <p style="margin-top:6px;font-size:12px">PNG, JPG, JPEG · up to 4 files</p>
        </div>
        <div class="file-list" id="fileList"></div>
        <button class="btn btn-run" id="runBtn" disabled onclick="runScreening()">
          ▶ Screen &amp; Rank Candidates
        </button>
        <div class="prog-wrap" id="progWrap">
          <div class="prog" id="prog" style="width:0%"></div>
        </div>
        <div class="status" id="status"></div>
      </div>
    </div>

    <!-- RIGHT PANEL -->
    <div id="results">
      <div class="empty-state">
        <span class="icon">🤖</span>
        Upload resume images and click<br/><strong>Screen &amp; Rank Candidates</strong> to see results
      </div>
    </div>
  </div>
</div>

<script>
// Render keyword cloud from server data
fetch('/keywords').then(r=>r.json()).then(data=>{
  const cloud = document.getElementById('kwCloud');
  data.forEach(({kw,weight})=>{
    const el = document.createElement('span');
    el.className = `kw kw-${weight}`;
    el.textContent = kw;
    cloud.appendChild(el);
  });
});

let files = [];
const drop = document.getElementById('drop');
const fi = document.getElementById('fileInput');

drop.addEventListener('dragover',e=>{e.preventDefault();drop.classList.add('over')});
drop.addEventListener('dragleave',()=>drop.classList.remove('over'));
drop.addEventListener('drop',e=>{e.preventDefault();drop.classList.remove('over');addFiles(e.dataTransfer.files)});
fi.addEventListener('change',()=>addFiles(fi.files));

function addFiles(newFiles){
  for(const f of newFiles){
    if(files.length>=4){setStatus('Max 4 images allowed.');break;}
    if(!files.find(x=>x.name===f.name)) files.push(f);
  }
  renderFiles();checkReady();
}
function removeFile(name){files=files.filter(f=>f.name!==name);renderFiles();checkReady();}
function renderFiles(){
  document.getElementById('fileList').innerHTML=files.map(f=>`
    <div class="fi">
      <div class="fi-name">${f.name}</div>
      <div class="fi-size">${(f.size/1024).toFixed(1)}KB</div>
      <button class="fi-rm" onclick="removeFile('${f.name}')" title="Remove">✕</button>
    </div>`).join('');
}
function checkReady(){
  const btn=document.getElementById('runBtn');
  btn.disabled=files.length===0;
}
function setStatus(msg,pct){
  document.getElementById('status').textContent=msg;
  if(pct!==undefined){
    document.getElementById('progWrap').style.display='block';
    document.getElementById('prog').style.width=pct+'%';
  }
}

async function runScreening(){
  const btn=document.getElementById('runBtn');
  btn.disabled=true;
  document.getElementById('results').innerHTML='<div class="empty-state"><span class="icon">⏳</span>Analyzing resumes…</div>';
  setStatus('Preparing upload…',5);

  const fd=new FormData();
  files.forEach(f=>fd.append('resumes',f));

  setStatus('Uploading & running OCR…',20);
  try{
    const resp=await fetch('/screen',{method:'POST',body:fd});
    setStatus('AI matching in progress…',70);
    const data=await resp.json();
    if(data.error){setStatus('Error: '+data.error,0);return;}
    setStatus(`Done! Ranked ${data.results.length} candidate${data.results.length>1?'s':''}. `,100);
    renderResults(data.results);
  }catch(e){
    setStatus('Failed: '+e.message,0);
  }
  btn.disabled=false;
}

function catColor(v){if(v>=65)return'#00D4AA';if(v>=35)return'#F0A020';return'#E24B4A';}
function scoreClass(s){if(s>=65)return'';if(s>=40)return' mid';return' low';}
function rankClass(i){const m=['rd-1','rd-2','rd-3'];return m[i]||'rd-n';}

function toggle(i){
  const body=document.getElementById('rb-'+i);
  const arr=document.getElementById('ra-'+i);
  body.classList.toggle('open');
  arr.classList.toggle('open');
}

function renderResults(results){
  const area=document.getElementById('results');
  if(!results.length){area.innerHTML='<div class="empty-state">No results found.</div>';return;}

  let html=`<div class="results-header">
    <div class="results-title">Ranked Candidates</div>
    <div class="results-meta">${results.length} resume${results.length>1?'s':''} · sorted by match score</div>
  </div>`;

  results.forEach((r,i)=>{
    const isTop=i===0;
    const cats=r.category_scores||{};
    html+=`
    <div class="r-card${isTop?' top-pick':''}">
      <div class="r-header" onclick="toggle(${i})">
        <div class="rank-dot ${rankClass(i)}">#${i+1}</div>
        <div class="r-info">
          <div class="r-name">${r.name}${isTop?'<span class="top-badge">TOP</span>':''}</div>
          <div class="r-file">${r.filename}</div>
        </div>
        <div class="r-score${scoreClass(r.score)}">${r.score}<span style="font-size:14px;color:var(--muted)">%</span></div>
        <span class="r-rec" style="background:${r.rec_bg};color:${r.rec_color}">${r.recommendation}</span>
        <span class="r-arrow" id="ra-${i}">▼</span>
      </div>
      <div class="r-body" id="rb-${i}">
        <div class="r-inner">
          <div style="font-size:12px;color:var(--muted);margin-top:12px;margin-bottom:4px">CATEGORY BREAKDOWN</div>
          ${Object.entries(cats).map(([cat,val])=>`
          <div class="cat-row">
            <div class="cat-label">${cat}</div>
            <div class="cat-track"><div class="cat-fill" style="width:${val}%;background:${catColor(val)}"></div></div>
            <div class="cat-val">${val}%</div>
          </div>`).join('')}
          <div style="font-size:12px;color:var(--muted);margin-top:16px;margin-bottom:6px">
            MATCHED KEYWORDS <span style="color:var(--teal)">(${r.matched_count} / ${r.total_keywords})</span>
          </div>
          <div class="kw-matched">
            ${r.matched_keywords.map(k=>`<span class="kw-match">${k}</span>`).join('')}
          </div>
          <div style="font-size:12px;color:var(--muted);margin-top:14px;margin-bottom:4px">OCR TEXT PREVIEW</div>
          <div class="preview-text">${r.text_preview}…</div>
        </div>
      </div>
    </div>`;
  });

  area.innerHTML=html;
}
</script>
</body>
</html>
"""


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/keywords")
def keywords():
    return jsonify([{"kw": k, "weight": v} for k, v in KEYWORDS.items()])


@app.route("/screen", methods=["POST"])
def screen():
    uploaded = request.files.getlist("resumes")
    if not uploaded:
        return jsonify({"error": "No files uploaded"}), 400
    if len(uploaded) > 4:
        return jsonify({"error": "Maximum 4 files allowed"}), 400

    results = []
    for f in uploaded:
        raw = f.read()
        try:
            text = extract_text_from_image(raw)
        except Exception as e:
            text = f"[OCR failed: {e}]"
        result = analyze_resume(text, f.filename)
        result["total_keywords"] = len(KEYWORDS)
        results.append(result)

    results.sort(key=lambda x: x["score"], reverse=True)
    return jsonify({"results": results})


if __name__ == "__main__":
    import webbrowser, threading
    print("\n🤖  Robotics Resume Screener")
    print("    Opening: http://localhost:5000\n")
    threading.Timer(1.2, lambda: webbrowser.open("http://localhost:5000")).start()
    app.run(debug=False, port=5000)