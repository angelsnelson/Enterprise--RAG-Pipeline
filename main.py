from fastapi import FastAPI, HTTPException, File, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import os
import shutil
from rag_engine import EnterpriseRAG

# 1. Initialize our Web Server and our AI Engine (Reloaded)
app = FastAPI(title="Enterprise AI Knowledge API")
rag = EnterpriseRAG()

# 2. Define what a user query should look like (Data validation)
class QueryRequest(BaseModel):
    question: str

# 3. Create the 'Status' Route (To display configuration and file inventory)
@app.get("/api/v1/status")
def get_status():
    try:
        # Check files in docs directory
        docs_list = []
        if os.path.exists(rag.data_dir):
            docs_list = [f for f in os.listdir(rag.data_dir) if f.endswith('.pdf')]
        
        return {
            "status": "active",
            "provider": rag.llm_provider,
            "db_dir": rag.db_dir,
            "documents": docs_list,
            "details": {
                "embedding_model": getattr(rag.embeddings, 'model', 'unknown'),
                "llm_model": getattr(rag.llm, 'model', 'unknown')
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# 4. Create the 'Ingest' Route (To process uploaded PDFs)
@app.post("/api/v1/ingest")
def trigger_ingestion():
    try:
        message = rag.ingest_documents()
        return {"status": "success", "message": message}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# 5. Create the 'Upload' Route (To upload and auto-ingest a PDF)
@app.post("/api/v1/upload")
async def upload_file(file: UploadFile = File(...)):
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    
    try:
        os.makedirs(rag.data_dir, exist_ok=True)
        file_path = os.path.join(rag.data_dir, file.filename)
        
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # Re-trigger ingestion to index the new document
        ingest_msg = rag.ingest_documents()
        
        return {
            "status": "success",
            "filename": file.filename,
            "message": f"Successfully uploaded and indexed: {file.filename}. {ingest_msg}"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# 6. Create the 'Query' Route (To ask questions)
@app.post("/api/v1/query")
def ask_question(payload: QueryRequest):
    try:
        answer = rag.query(payload.question)
        return {"query": payload.question, "answer": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# 7. Serve the Web GUI at the root endpoint
@app.get("/", response_class=HTMLResponse)
def get_gui():
    html_content = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Enterprise AI Knowledge Base</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-color: #0b0f19;
            --panel-bg: rgba(22, 28, 45, 0.6);
            --border-color: rgba(255, 255, 255, 0.08);
            --accent-primary: #6366f1;
            --accent-secondary: #8b5cf6;
            --text-primary: #f3f4f6;
            --text-secondary: #9ca3af;
            --success-color: #10b981;
            --error-color: #ef4444;
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }

        body {
            font-family: 'Inter', sans-serif;
            background-color: var(--bg-color);
            color: var(--text-primary);
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            overflow-x: hidden;
            background-image: 
                radial-gradient(circle at 10% 20%, rgba(99, 102, 241, 0.15) 0%, transparent 40%),
                radial-gradient(circle at 90% 80%, rgba(139, 92, 246, 0.15) 0%, transparent 40%);
        }

        .container {
            width: 90%;
            max-width: 1200px;
            height: 85vh;
            background: var(--panel-bg);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border: 1px solid var(--border-color);
            border-radius: 20px;
            display: grid;
            grid-template-columns: 320px 1fr;
            box-shadow: 0 20px 40px rgba(0, 0, 0, 0.5);
            overflow: hidden;
        }

        /* Sidebar Section */
        .sidebar {
            background: rgba(13, 17, 28, 0.8);
            border-right: 1px solid var(--border-color);
            padding: 24px;
            display: flex;
            flex-direction: column;
            gap: 24px;
            overflow-y: auto;
        }

        .brand {
            display: flex;
            flex-direction: column;
            gap: 6px;
        }

        .brand h2 {
            font-size: 1.25rem;
            font-weight: 700;
            background: linear-gradient(135deg, var(--accent-primary), var(--accent-secondary));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            background: rgba(255, 255, 255, 0.05);
            padding: 6px 12px;
            border-radius: 20px;
            font-size: 0.75rem;
            color: var(--text-secondary);
            border: 1px solid var(--border-color);
            width: fit-content;
            text-transform: uppercase;
            font-weight: 600;
            letter-spacing: 0.5px;
        }

        .status-indicator {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background-color: var(--success-color);
            box-shadow: 0 0 8px var(--success-color);
        }

        .section-title {
            font-size: 0.8rem;
            font-weight: 600;
            color: var(--text-secondary);
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-bottom: 8px;
        }

        /* Document Upload Dropzone */
        .dropzone {
            border: 2px dashed rgba(99, 102, 241, 0.3);
            border-radius: 12px;
            padding: 24px;
            text-align: center;
            cursor: pointer;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            background: rgba(255, 255, 255, 0.02);
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            gap: 8px;
        }

        .dropzone:hover {
            border-color: var(--accent-primary);
            background: rgba(99, 102, 241, 0.05);
        }

        .dropzone svg {
            width: 32px;
            height: 32px;
            stroke: var(--accent-primary);
            margin-bottom: 4px;
        }

        .dropzone p {
            font-size: 0.75rem;
            color: var(--text-secondary);
        }

        .dropzone strong {
            color: var(--text-primary);
            font-weight: 500;
        }

        /* Document Inventory List */
        .doc-list-container {
            flex-grow: 1;
            display: flex;
            flex-direction: column;
            gap: 10px;
        }

        .doc-list {
            list-style: none;
            display: flex;
            flex-direction: column;
            gap: 8px;
            max-height: 250px;
            overflow-y: auto;
        }

        .doc-item {
            background: rgba(255, 255, 255, 0.03);
            padding: 10px 12px;
            border-radius: 8px;
            font-size: 0.75rem;
            display: flex;
            align-items: center;
            gap: 8px;
            border: 1px solid rgba(255, 255, 255, 0.03);
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            color: var(--text-primary);
        }

        .doc-item svg {
            flex-shrink: 0;
            width: 14px;
            height: 14px;
            stroke: var(--accent-primary);
        }

        /* Main Chat Workspace */
        .workspace {
            display: flex;
            flex-direction: column;
            background: rgba(10, 14, 23, 0.4);
            height: 100%;
            overflow: hidden;
        }

        .chat-header {
            padding: 20px 24px;
            border-bottom: 1px solid var(--border-color);
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .chat-header-info h3 {
            font-size: 1rem;
            font-weight: 600;
        }

        .chat-header-info p {
            font-size: 0.75rem;
            color: var(--text-secondary);
        }

        .chat-history {
            flex-grow: 1;
            padding: 24px;
            overflow-y: auto;
            display: flex;
            flex-direction: column;
            gap: 16px;
            scroll-behavior: smooth;
        }

        /* Chat Bubbles */
        .message {
            display: flex;
            gap: 12px;
            max-width: 80%;
            animation: fadeIn 0.4s ease-out forwards;
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(8px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .message.system {
            align-self: flex-start;
        }

        .message.user {
            align-self: flex-end;
            flex-direction: row-reverse;
        }

        .avatar {
            width: 32px;
            height: 32px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 0.75rem;
            font-weight: 700;
            flex-shrink: 0;
        }

        .message.system .avatar {
            background: linear-gradient(135deg, var(--accent-primary), var(--accent-secondary));
            color: #fff;
        }

        .message.user .avatar {
            background: rgba(255, 255, 255, 0.1);
            color: var(--text-primary);
            border: 1px solid var(--border-color);
        }

        .bubble {
            padding: 12px 16px;
            border-radius: 16px;
            font-size: 0.85rem;
            line-height: 1.5;
            white-space: pre-wrap;
        }

        .message.system .bubble {
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid var(--border-color);
            color: var(--text-primary);
            border-top-left-radius: 4px;
        }

        .message.user .bubble {
            background: var(--accent-primary);
            color: #ffffff;
            border-top-right-radius: 4px;
        }

        /* Suggestions chips */
        .suggestions {
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
            padding: 8px 24px;
        }

        .suggestion-chip {
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid var(--border-color);
            padding: 8px 14px;
            border-radius: 18px;
            font-size: 0.75rem;
            color: var(--text-secondary);
            cursor: pointer;
            transition: all 0.2s ease;
        }

        .suggestion-chip:hover {
            background: rgba(99, 102, 241, 0.1);
            border-color: var(--accent-primary);
            color: var(--text-primary);
        }

        /* Input Container */
        .chat-input-container {
            padding: 16px 24px 24px;
            display: flex;
            gap: 12px;
            align-items: center;
        }

        .input-wrapper {
            position: relative;
            flex-grow: 1;
        }

        .chat-input {
            width: 100%;
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 14px 18px;
            color: var(--text-primary);
            font-size: 0.85rem;
            font-family: inherit;
            outline: none;
            transition: border-color 0.2s ease;
        }

        .chat-input:focus {
            border-color: var(--accent-primary);
            box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.15);
        }

        .send-btn {
            background: linear-gradient(135deg, var(--accent-primary), var(--accent-secondary));
            border: none;
            color: white;
            padding: 0 20px;
            height: 48px;
            border-radius: 12px;
            font-weight: 600;
            font-size: 0.85rem;
            cursor: pointer;
            transition: opacity 0.2s ease, transform 0.1s ease;
            display: flex;
            align-items: center;
            gap: 6px;
        }

        .send-btn:hover {
            opacity: 0.9;
        }

        .send-btn:active {
            transform: scale(0.98);
        }

        .send-btn svg {
            width: 16px;
            height: 16px;
            fill: currentColor;
        }

        /* Custom scrollbar */
        ::-webkit-scrollbar {
            width: 6px;
        }
        ::-webkit-scrollbar-track {
            background: transparent;
        }
        ::-webkit-scrollbar-thumb {
            background: rgba(255, 255, 255, 0.1);
            border-radius: 4px;
        }
        ::-webkit-scrollbar-thumb:hover {
            background: rgba(255, 255, 255, 0.2);
        }

        /* Notification Toast */
        .toast {
            position: fixed;
            bottom: 24px;
            right: 24px;
            background: rgba(13, 17, 28, 0.95);
            border: 1px solid var(--border-color);
            padding: 16px 20px;
            border-radius: 12px;
            box-shadow: 0 10px 25px rgba(0,0,0,0.5);
            display: flex;
            align-items: center;
            gap: 12px;
            z-index: 100;
            transform: translateY(100px);
            opacity: 0;
            transition: all 0.3s cubic-bezier(0.175, 0.885, 0.32, 1.275);
            pointer-events: none;
            font-size: 0.8rem;
        }

        .toast.show {
            transform: translateY(0);
            opacity: 1;
        }

        .toast-icon {
            width: 18px;
            height: 18px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }

        .toast-icon.success {
            background: var(--success-color);
            color: white;
        }

        .toast-icon.error {
            background: var(--error-color);
            color: white;
        }

        /* Loading Spinner */
        .spinner {
            display: inline-block;
            width: 16px;
            height: 16px;
            border: 2px solid rgba(255, 255, 255, 0.3);
            border-radius: 50%;
            border-top-color: white;
            animation: spin 0.8s linear infinite;
        }

        @keyframes spin {
            to { transform: rotate(360deg); }
        }

        /* Mobile hamburger button */
        .menu-toggle {
            display: none;
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid var(--border-color);
            color: var(--text-primary);
            padding: 8px;
            border-radius: 8px;
            cursor: pointer;
            align-items: center;
            justify-content: center;
        }
        .menu-toggle svg {
            width: 20px;
            height: 20px;
            stroke: currentColor;
            fill: none;
        }

        /* Sidebar close button */
        .sidebar-close {
            display: none;
            position: absolute;
            top: 24px;
            right: 24px;
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid var(--border-color);
            color: var(--text-secondary);
            padding: 6px;
            border-radius: 6px;
            cursor: pointer;
        }
        .sidebar-close svg {
            width: 18px;
            height: 18px;
            stroke: currentColor;
            fill: none;
        }

        .sidebar-overlay {
            display: none;
            position: fixed;
            top: 0;
            left: 0;
            width: 100vw;
            height: 100vh;
            background: rgba(0, 0, 0, 0.6);
            backdrop-filter: blur(4px);
            -webkit-backdrop-filter: blur(4px);
            z-index: 999;
        }

        /* Responsive Media Queries */
        @media (max-width: 768px) {
            body {
                align-items: flex-start;
                padding: 0;
            }

            .container {
                grid-template-columns: 1fr;
                width: 100vw;
                height: 100vh;
                border-radius: 0;
                border: none;
            }

            .sidebar {
                position: fixed;
                left: -320px;
                top: 0;
                width: 300px;
                height: 100vh;
                z-index: 1000;
                background: #0d111c;
                box-shadow: 10px 0 30px rgba(0, 0, 0, 0.7);
                transition: left 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            }

            .sidebar.open {
                left: 0;
            }

            .sidebar-overlay.open {
                display: block;
            }

            .menu-toggle {
                display: flex;
            }

            .sidebar-close {
                display: block;
            }

            .chat-header {
                padding: 16px 20px;
                gap: 12px;
                justify-content: flex-start;
            }

            .chat-history {
                padding: 16px;
            }

            .message {
                max-width: 90%;
            }

            .chat-input-container {
                padding: 12px 16px 16px;
            }
            
            .suggestions {
                padding: 4px 16px;
                max-height: 80px;
                overflow-y: auto;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <!-- Sidebar -->
        <div class="sidebar" id="sidebar">
            <button class="sidebar-close" onclick="toggleSidebar(false)" aria-label="Close sidebar">
                <svg viewBox="0 0 24 24" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <line x1="18" y1="6" x2="6" y2="18"></line>
                    <line x1="6" y1="6" x2="18" y2="18"></line>
                </svg>
            </button>
            <div class="brand">
                <h2>Enterprise AI</h2>
                <div class="status-pill">
                    <span class="status-indicator" id="status-dot"></span>
                    <span id="provider-badge">Loading...</span>
                </div>
            </div>

            <hr style="border: 0; border-top: 1px solid var(--border-color);" />

            <div class="upload-section">
                <h4 class="section-title">Add Documents</h4>
                <div class="dropzone" id="dropzone" onclick="document.getElementById('file-input').click()">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
                        <polyline points="17 8 12 3 7 8"></polyline>
                        <line x1="12" y1="3" x2="12" y2="15"></line>
                    </svg>
                    <p><strong>Click to upload</strong></p>
                    <p>or drag and drop PDF here</p>
                    <input type="file" id="file-input" accept="application/pdf" style="display: none;" onchange="handleFileUpload(this.files[0])">
                </div>
            </div>

            <div class="doc-list-container">
                <h4 class="section-title">Ingested Files</h4>
                <ul class="doc-list" id="doc-list">
                    <li class="doc-item" style="justify-content: center; color: var(--text-secondary); background: transparent; border: none;">No files ingested.</li>
                </ul>
            </div>
        </div>

        <!-- Chat Workspace -->
        <div class="workspace">
            <div class="chat-header">
                <button class="menu-toggle" onclick="toggleSidebar(true)" aria-label="Open sidebar">
                    <svg viewBox="0 0 24 24" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <line x1="3" y1="12" x2="21" y2="12"></line>
                        <line x1="3" y1="6" x2="21" y2="6"></line>
                        <line x1="3" y1="18" x2="21" y2="18"></line>
                    </svg>
                </button>
                <div class="chat-header-info">
                    <h3>Knowledge Assistant</h3>
                    <p id="model-details">Loading active models...</p>
                </div>
            </div>

            <div class="chat-history" id="chat-history">
                <div class="message system">
                    <div class="avatar">AI</div>
                    <div class="bubble">Hello! I am your enterprise assistant. Ask me anything about your uploaded documents. I will answer strictly based on the context.</div>
                </div>
            </div>

            <div class="suggestions">
                <span class="suggestion-chip" onclick="applySuggestion(this.innerText)">What is Angel Nelson's professional experience?</span>
                <span class="suggestion-chip" onclick="applySuggestion(this.innerText)">List the AI and ML research roles.</span>
            </div>

            <div class="chat-input-container">
                <div class="input-wrapper">
                    <input type="text" id="chat-input" class="chat-input" placeholder="Ask a question about the documents..." onkeydown="if(event.key === 'Enter') sendMessage()">
                </div>
                <button class="send-btn" id="send-btn" onclick="sendMessage()">
                    <span>Send</span>
                    <svg viewBox="0 0 24 24"><path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z"/></svg>
                </button>
            </div>
        </div>
    </div>

    <!-- Sidebar backdrop overlay for mobile -->
    <div class="sidebar-overlay" id="sidebar-overlay" onclick="toggleSidebar(false)"></div>

    <!-- Toast alerts -->
    <div class="toast" id="toast">
        <div class="toast-icon" id="toast-icon">✓</div>
        <span id="toast-msg">Success</span>
    </div>

    <script>
        // Sidebar toggle for mobile devices
        function toggleSidebar(show) {
            const sidebar = document.getElementById('sidebar');
            const overlay = document.getElementById('sidebar-overlay');
            if (show) {
                sidebar.classList.add('open');
                overlay.classList.add('open');
            } else {
                sidebar.classList.remove('open');
                overlay.classList.remove('open');
            }
        }

        const chatHistory = document.getElementById('chat-history');
        const chatInput = document.getElementById('chat-input');
        const sendBtn = document.getElementById('send-btn');
        const docList = document.getElementById('doc-list');
        const providerBadge = document.getElementById('provider-badge');
        const statusDot = document.getElementById('status-dot');
        const modelDetails = document.getElementById('model-details');

        // Drag & drop handlers
        const dropzone = document.getElementById('dropzone');
        ['dragenter', 'dragover'].forEach(eventName => {
            dropzone.addEventListener(eventName, (e) => {
                e.preventDefault();
                dropzone.style.borderColor = 'var(--accent-secondary)';
                dropzone.style.background = 'rgba(139, 92, 246, 0.05)';
            }, false);
        });

        ['dragleave', 'drop'].forEach(eventName => {
            dropzone.addEventListener(eventName, (e) => {
                e.preventDefault();
                dropzone.style.borderColor = 'rgba(99, 102, 241, 0.3)';
                dropzone.style.background = 'rgba(255, 255, 255, 0.02)';
            }, false);
        });

        dropzone.addEventListener('drop', (e) => {
            const dt = e.dataTransfer;
            const files = dt.files;
            if (files.length > 0) {
                handleFileUpload(files[0]);
            }
        });

        // Initialize status and inventory list
        async function fetchStatus() {
            try {
                const res = await fetch('/api/v1/status');
                if (res.ok) {
                    const data = await res.json();
                    providerBadge.innerText = data.provider;
                    statusDot.style.backgroundColor = 'var(--success-color)';
                    statusDot.style.boxShadow = '0 0 8px var(--success-color)';
                    modelDetails.innerText = `Active LLM: ${data.details.llm_model} | Embeddings: ${data.details.embedding_model}`;
                    
                    // Display documents
                    if (data.documents && data.documents.length > 0) {
                        docList.innerHTML = data.documents.map(doc => `
                            <li class="doc-item" title="${doc}">
                                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                                    <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
                                    <polyline points="14 2 14 8 20 8"></polyline>
                                    <line x1="16" y1="13" x2="8" y2="13"></line>
                                    <line x1="16" y1="17" x2="8" y2="17"></line>
                                    <polyline points="10 9 9 9 8 9"></polyline>
                                </svg>
                                <span>${doc}</span>
                            </li>
                        `).join('');
                    } else {
                        docList.innerHTML = '<li class="doc-item" style="justify-content: center; color: var(--text-secondary); background: transparent; border: none;">No files ingested.</li>';
                    }
                } else {
                    providerBadge.innerText = 'offline';
                    statusDot.style.backgroundColor = 'var(--error-color)';
                    statusDot.style.boxShadow = '0 0 8px var(--error-color)';
                }
            } catch (err) {
                providerBadge.innerText = 'offline';
                statusDot.style.backgroundColor = 'var(--error-color)';
                statusDot.style.boxShadow = '0 0 8px var(--error-color)';
            }
        }

        // Show Toast
        function showToast(message, isError = false) {
            const toast = document.getElementById('toast');
            const toastIcon = document.getElementById('toast-icon');
            const toastMsg = document.getElementById('toast-msg');

            toastMsg.innerText = message;
            if (isError) {
                toastIcon.innerText = '✗';
                toastIcon.className = 'toast-icon error';
            } else {
                toastIcon.innerText = '✓';
                toastIcon.className = 'toast-icon success';
            }

            toast.classList.add('show');
            setTimeout(() => {
                toast.classList.remove('show');
            }, 4000);
        }

        // Handle File Uploads
        async function handleFileUpload(file) {
            if (!file) return;
            if (!file.name.endsWith('.pdf')) {
                showToast("Only PDF files are supported.", true);
                return;
            }

            const formData = new FormData();
            formData.append('file', file);

            // Change dropzone appearance to loading
            dropzone.innerHTML = `<div class="spinner"></div><p style="margin-top: 8px;">Uploading & indexing...</p>`;
            dropzone.style.pointerEvents = 'none';

            try {
                const res = await fetch('/api/v1/upload', {
                    method: 'POST',
                    body: formData
                });

                if (res.ok) {
                    const data = await res.json();
                    showToast(data.filename + " successfully ingested!");
                    fetchStatus();
                } else {
                    const errData = await res.json();
                    showToast(errData.detail || "Upload failed.", true);
                }
            } catch (err) {
                showToast("An error occurred during upload.", true);
            } finally {
                // Restore dropzone appearance
                dropzone.style.pointerEvents = 'auto';
                dropzone.innerHTML = `
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
                        <polyline points="17 8 12 3 7 8"></polyline>
                        <line x1="12" y1="3" x2="12" y2="15"></line>
                    </svg>
                    <p><strong>Click to upload</strong></p>
                    <p>or drag and drop PDF here</p>
                `;
            }
        }

        // Apply suggestions
        function applySuggestion(text) {
            chatInput.value = text;
            sendMessage();
        }

        // Send Chat Messages
        async function sendMessage() {
            const question = chatInput.value.trim();
            if (!question) return;

            // Render user bubble
            appendMessage(question, 'user');
            chatInput.value = '';

            // Disable button and input during processing
            sendBtn.disabled = true;
            sendBtn.innerHTML = `<span>Thinking...</span><div class="spinner"></div>`;
            chatInput.disabled = true;

            // Add thinking placeholder
            const thinkingId = 'thinking-' + Date.now();
            const thinkingBubble = document.createElement('div');
            thinkingBubble.className = 'message system';
            thinkingBubble.id = thinkingId;
            thinkingBubble.innerHTML = `
                <div class="avatar">AI</div>
                <div class="bubble" style="display: flex; align-items: center; gap: 8px;">
                    Searching documents... <div class="spinner" style="border-top-color: var(--accent-primary);"></div>
                </div>
            `;
            chatHistory.appendChild(thinkingBubble);
            chatHistory.scrollTop = chatHistory.scrollHeight;

            try {
                const res = await fetch('/api/v1/query', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ question: question })
                });

                // Remove thinking indicator
                const tempBubble = document.getElementById(thinkingId);
                if (tempBubble) tempBubble.remove();

                if (res.ok) {
                    const data = await res.json();
                    appendMessage(data.answer, 'system');
                } else {
                    const errData = await res.json();
                    appendMessage("Error: " + (errData.detail || "Unable to retrieve answer."), 'system');
                    showToast("Failed to fetch response.", true);
                }
            } catch (err) {
                const tempBubble = document.getElementById(thinkingId);
                if (tempBubble) tempBubble.remove();
                appendMessage("Failed to connect to the backend API. Please make sure Uvicorn is running.", 'system');
                showToast("Connection error.", true);
            } finally {
                sendBtn.disabled = false;
                sendBtn.innerHTML = `<span>Send</span><svg viewBox="0 0 24 24"><path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z"/></svg>`;
                chatInput.disabled = false;
                chatInput.focus();
            }
        }

        function appendMessage(text, sender) {
            const messageElement = document.createElement('div');
            messageElement.className = `message ${sender}`;
            
            const avatarText = sender === 'system' ? 'AI' : 'ME';
            
            messageElement.innerHTML = `
                <div class="avatar">${avatarText}</div>
                <div class="bubble">${escapeHtml(text)}</div>
            `;
            
            chatHistory.appendChild(messageElement);
            chatHistory.scrollTop = chatHistory.scrollHeight;
        }

        function escapeHtml(text) {
            const map = {
                '&': '&amp;',
                '<': '&lt;',
                '>': '&gt;',
                '"': '&quot;',
                "'": '&#039;'
            };
            return text.replace(/[&<>"']/g, function(m) { return map[m]; });
        }

        // Run fetchStatus on load
        fetchStatus();
    </script>
</body>
</html>
"""
    return HTMLResponse(content=html_content, status_code=200)