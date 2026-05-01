from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from app.database import engine
from app import models
from app.routes import router


models.Base.metadata.create_all(bind=engine)

app = FastAPI(title="Todo App")
app.include_router(router)

HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Taskflow</title>
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Sans:wght@300;400;500&display=swap" rel="stylesheet"/>
<style>
  :root{
    --bg:#0a0a0f;--surface:#13131a;--border:#1e1e2e;
    --accent:#7c6af7;--accent2:#f76a8a;--text:#e8e8f0;--muted:#6b6b80;
  }
  *{box-sizing:border-box;margin:0;padding:0}
  body{background:var(--bg);color:var(--text);font-family:'DM Sans',sans-serif;min-height:100vh;padding:2rem 1rem}
  body::before{content:'';position:fixed;top:-40%;left:-20%;width:60vw;height:60vw;
    background:radial-gradient(circle,rgba(124,106,247,.12) 0%,transparent 70%);pointer-events:none;z-index:0}
  body::after{content:'';position:fixed;bottom:-30%;right:-10%;width:50vw;height:50vw;
    background:radial-gradient(circle,rgba(247,106,138,.08) 0%,transparent 70%);pointer-events:none;z-index:0}
  .wrap{max-width:640px;margin:0 auto;position:relative;z-index:1}
  h1{font-family:'Syne',sans-serif;font-size:2.6rem;font-weight:800;letter-spacing:-.03em;
     background:linear-gradient(135deg,#fff 30%,var(--accent));
     -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text}
  .subtitle{color:var(--muted);font-size:.9rem;margin-top:.3rem;font-weight:300}
  .card{background:var(--surface);border:1px solid var(--border);border-radius:16px;padding:1.5rem;margin-bottom:1.5rem}
  input,textarea{width:100%;background:transparent;border:1px solid var(--border);border-radius:10px;
    color:var(--text);font-family:'DM Sans',sans-serif;font-size:.95rem;padding:.7rem 1rem;
    outline:none;transition:border .2s;resize:none;margin-bottom:.75rem}
  input:focus,textarea:focus{border-color:var(--accent)}
  input::placeholder,textarea::placeholder{color:var(--muted)}
  .btn{font-family:'Syne',sans-serif;font-weight:700;font-size:.85rem;letter-spacing:.05em;
       text-transform:uppercase;cursor:pointer;border:none;border-radius:10px;padding:.7rem 1.4rem;
       transition:opacity .2s,transform .1s;width:100%}
  .btn:active{transform:scale(.97)}
  .btn-primary{background:var(--accent);color:#fff}
  .btn-primary:hover{opacity:.85}
  .btn-secondary{background:transparent;border:1px solid var(--border);color:var(--muted);margin-top:.5rem}
  .btn-secondary:hover{border-color:var(--accent);color:var(--accent)}
  .error{color:var(--accent2);font-size:.85rem;margin-bottom:.75rem;display:none}
  .stats{display:flex;gap:1rem;margin-bottom:1.5rem}
  .stat{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:.75rem 1.2rem;flex:1;text-align:center}
  .stat-num{font-family:'Syne',sans-serif;font-size:1.6rem;font-weight:800}
  .stat-num.accent{color:var(--accent)}
  .stat-num.accent2{color:var(--accent2)}
  .stat-label{font-size:.75rem;color:var(--muted);margin-top:.1rem}
  .add-box{background:var(--surface);border:1px solid var(--border);border-radius:16px;padding:1.25rem;margin-bottom:2rem}
  .list{display:flex;flex-direction:column;gap:.75rem}
  .task{background:var(--surface);border:1px solid var(--border);border-radius:14px;
        padding:1rem 1.2rem;display:flex;align-items:flex-start;gap:1rem;
        transition:border-color .2s;animation:slideIn .3s ease}
  @keyframes slideIn{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:none}}
  .task:hover{border-color:var(--accent)}
  .task.done{opacity:.5}
  .task.done .task-title{text-decoration:line-through;color:var(--muted)}
  .check{width:22px;height:22px;border-radius:50%;border:2px solid var(--border);
         background:transparent;cursor:pointer;flex-shrink:0;margin-top:2px;
         transition:background .2s,border-color .2s;display:flex;align-items:center;justify-content:center}
  .check.checked{background:var(--accent);border-color:var(--accent)}
  .check.checked::after{content:'✓';color:#fff;font-size:.75rem;font-weight:700}
  .task-body{flex:1;min-width:0}
  .task-title{font-size:.95rem;font-weight:500;word-break:break-word}
  .task-desc{font-size:.82rem;color:var(--muted);margin-top:.3rem;word-break:break-word}
  .task-meta{font-size:.75rem;color:var(--muted);margin-top:.5rem}
  .del{background:transparent;border:none;color:var(--muted);cursor:pointer;font-size:1.1rem;
       padding:.2rem;border-radius:6px;transition:color .2s;flex-shrink:0}
  .del:hover{color:var(--accent2)}
  .empty{text-align:center;padding:3rem 1rem;color:var(--muted)}
  .empty-icon{font-size:3rem;margin-bottom:.75rem}
  .filters{display:flex;gap:.5rem;margin-bottom:1.25rem}
  .filter-btn{background:transparent;border:1px solid var(--border);color:var(--muted);
              border-radius:8px;padding:.4rem .9rem;font-family:'DM Sans',sans-serif;
              font-size:.82rem;cursor:pointer;transition:all .2s}
  .filter-btn.active{border-color:var(--accent);color:var(--accent);background:rgba(124,106,247,.1)}
  .topbar{display:flex;justify-content:space-between;align-items:center;margin-bottom:2rem}
  .user-info{font-size:.85rem;color:var(--muted)}
  .user-info span{color:var(--accent);font-weight:500}
  .logout{background:transparent;border:1px solid var(--border);color:var(--muted);
          border-radius:8px;padding:.3rem .8rem;font-size:.8rem;cursor:pointer;transition:all .2s}
  .logout:hover{border-color:var(--accent2);color:var(--accent2)}
  .tab{display:flex;gap:.5rem;margin-bottom:1rem}
  .tab-btn{flex:1;background:transparent;border:1px solid var(--border);color:var(--muted);
           border-radius:8px;padding:.5rem;font-family:'DM Sans',sans-serif;font-size:.9rem;cursor:pointer;transition:all .2s}
  .tab-btn.active{border-color:var(--accent);color:var(--accent);background:rgba(124,106,247,.1)}
</style>
</head>
<body>
<div class="wrap">

  <!-- Auth Section -->
  <div id="auth-section">
    <header style="margin-bottom:2rem;text-align:center">
      <h1>Taskflow</h1>
      <p class="subtitle">Stay focused. Get things done. — Powered by AWS Pipeline</p>
    </header>
    <div class="card">
      <div class="tab">
        <button class="tab-btn active" onclick="switchTab('login')">Login</button>
        <button class="tab-btn" onclick="switchTab('register')">Register</button>
      </div>

      <!-- Login Form -->
      <div id="login-form">
        <div class="error" id="login-error"></div>
        <input id="login-username" placeholder="Username"/>
        <input id="login-password" type="password" placeholder="Password"/>
        <button class="btn btn-primary" onclick="login()">Login</button>
      </div>

      <!-- Register Form -->
      <div id="register-form" style="display:none">
        <div class="error" id="register-error"></div>
        <input id="reg-username" placeholder="Username"/>
        <input id="reg-email" placeholder="Email"/>
        <input id="reg-password" type="password" placeholder="Password"/>
        <button class="btn btn-primary" onclick="register()">Create Account</button>
      </div>
    </div>
  </div>

  <!-- App Section -->
  <div id="app-section" style="display:none">
    <div class="topbar">
      <div>
        <h1>Taskflow</h1>
        <p class="user-info">Welcome back, <span id="username-display"></span></p>
      </div>
      <button class="logout" onclick="logout()">Logout</button>
    </div>

    <div class="add-box">
      <input id="title" placeholder="What needs to be done?" maxlength="255"/>
      <textarea id="desc" rows="2" placeholder="Description (optional)" maxlength="500"></textarea>
      <button class="btn btn-primary" onclick="addTodo()">+ Add Task</button>
    </div>

    <div class="stats">
      <div class="stat"><div class="stat-num accent" id="total">0</div><div class="stat-label">Total</div></div>
      <div class="stat"><div class="stat-num" id="pending-count">0</div><div class="stat-label">Pending</div></div>
      <div class="stat"><div class="stat-num accent2" id="done-count">0</div><div class="stat-label">Done</div></div>
    </div>

    <div class="filters">
      <button class="filter-btn active" onclick="setFilter('all',this)">All</button>
      <button class="filter-btn" onclick="setFilter('pending',this)">Pending</button>
      <button class="filter-btn" onclick="setFilter('done',this)">Done</button>
    </div>

    <div class="list" id="list"></div>
  </div>
</div>

<script>
let todos=[], filter='all', token=localStorage.getItem('token'), username=localStorage.getItem('username');

// Check if already logged in
window.onload = () => {
  if(token) showApp();
}

function switchTab(tab){
  document.querySelectorAll('.tab-btn').forEach((b,i)=>b.classList.toggle('active', (tab==='login'&&i===0)||(tab==='register'&&i===1)));
  document.getElementById('login-form').style.display = tab==='login'?'block':'none';
  document.getElementById('register-form').style.display = tab==='register'?'block':'none';
}

async function login(){
  const u=document.getElementById('login-username').value.trim();
  const p=document.getElementById('login-password').value.trim();
  if(!u||!p) return showError('login-error','Please fill all fields');
  const r=await fetch('/login',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({username:u,password:p})});
  const data=await r.json();
  if(!r.ok) return showError('login-error', data.detail||'Login failed');
  localStorage.setItem('token', data.access_token);
  localStorage.setItem('username', u);
  token=data.access_token; username=u;
  showApp();
}

async function register(){
  const u=document.getElementById('reg-username').value.trim();
  const e=document.getElementById('reg-email').value.trim();
  const p=document.getElementById('reg-password').value.trim();
  if(!u||!e||!p) return showError('register-error','Please fill all fields');
  const r=await fetch('/register',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({username:u,email:e,password:p})});
  const data=await r.json();
  if(!r.ok) return showError('register-error', data.detail||'Registration failed');
  document.getElementById('login-username').value=u;
  switchTab('login');
  showError('login-error','Account created! Please login.');
  document.getElementById('login-error').style.color='#7c6af7';
  document.getElementById('login-error').style.display='block';
}

function showApp(){
  document.getElementById('auth-section').style.display='none';
  document.getElementById('app-section').style.display='block';
  document.getElementById('username-display').textContent=username;
  loadTodos();
}

function logout(){
  localStorage.removeItem('token');
  localStorage.removeItem('username');
  token=null; username=null;
  document.getElementById('auth-section').style.display='block';
  document.getElementById('app-section').style.display='none';
}

function showError(id, msg){
  const el=document.getElementById(id);
  el.textContent=msg; el.style.display='block';
}

async function loadTodos(){
  const r=await fetch('/todos',{headers:{'Authorization':`Bearer ${token}`}});
  if(r.status===401){logout();return;}
  todos=await r.json();
  render();
}

function render(){
  const list=document.getElementById('list');
  const filtered=todos.filter(t=>filter==='all'||(filter==='pending'&&!t.completed)||(filter==='done'&&t.completed));
  document.getElementById('total').textContent=todos.length;
  document.getElementById('pending-count').textContent=todos.filter(t=>!t.completed).length;
  document.getElementById('done-count').textContent=todos.filter(t=>t.completed).length;
  if(!filtered.length){list.innerHTML=`<div class="empty"><div class="empty-icon">✦</div>No tasks here yet.</div>`;return;}
  list.innerHTML=filtered.map(t=>`
    <div class="task${t.completed?' done':''}">
      <div class="check${t.completed?' checked':''}" onclick="toggle(${t.id},${t.completed})"></div>
      <div class="task-body">
        <div class="task-title">${esc(t.title)}</div>
        ${t.description?`<div class="task-desc">${esc(t.description)}</div>`:''}
        <div class="task-meta">${new Date(t.created_at).toLocaleDateString()}</div>
      </div>
      <button class="del" onclick="del(${t.id})">✕</button>
    </div>`).join('');
}

function esc(s){return s.replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}

async function addTodo(){
  const title=document.getElementById('title').value.trim();
  const desc=document.getElementById('desc').value.trim();
  if(!title)return;
  await fetch('/todos',{method:'POST',headers:{'Content-Type':'application/json','Authorization':`Bearer ${token}`},
    body:JSON.stringify({title,description:desc||null})});
  document.getElementById('title').value='';
  document.getElementById('desc').value='';
  loadTodos();
}

async function toggle(id,done){
  await fetch(`/todos/${id}`,{method:'PUT',headers:{'Content-Type':'application/json','Authorization':`Bearer ${token}`},
    body:JSON.stringify({completed:!done})});
  loadTodos();
}

async function del(id){
  await fetch(`/todos/${id}`,{method:'DELETE',headers:{'Authorization':`Bearer ${token}`}});
  loadTodos();
}

function setFilter(f,el){
  filter=f;
  document.querySelectorAll('.filter-btn').forEach(b=>b.classList.remove('active'));
  el.classList.add('active');
  render();
}

document.addEventListener('keydown',e=>{if(e.key==='Enter'&&token)addTodo()});
</script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
def root():
    return HTML
