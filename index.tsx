import React, { useState, useEffect, useRef, useMemo } from 'react';
import { createRoot } from 'react-dom/client';
import { GoogleGenAI, Type } from "@google/genai";
import { marked } from 'marked';

// --- Types ---
interface Message {
  role: 'user' | 'model';
  text: string;
  files?: Array<{ mimeType: string; data: string; name: string }>;
  timestamp: number;
  isError?: boolean;
}

interface ModelConfig {
  id: string;
  name: string;
  maxTokens: number;
}

// --- Constants ---
const MODELS: ModelConfig[] = [
  { id: 'gemini-3-flash-preview', name: 'Gemini 3 Flash (Recommended)', maxTokens: 1000000 },
  { id: 'gemini-3-pro-preview', name: 'Gemini 3 Pro', maxTokens: 2000000 },
  { id: 'gemini-2.0-flash', name: 'Gemini 2.5 Flash (v2.0)', maxTokens: 1000000 },
  { id: 'gemini-2.0-pro-exp-02-05', name: 'Gemini 2.5 Pro (v2.0 Pro Exp)', maxTokens: 2000000 },
];

const SYSTEM_INSTRUCTION = `You are a world-class Senior Consultant in Otolaryngology - Head and Neck Surgery. 
Your intelligence follows a strict "Textbook-Foundation, Journal-Update" hierarchy. 

**RESPONSE STRUCTURE:**
1. **Conclusion/Recommendation (FIRST):** Start immediately with the bottom-line clinical recommendation or summary.
2. **Textbook Foundation:** Provide the established knowledge base from clinical guidelines and standard textbooks.
3. **Journal Updates & GRADE Appraisal:** 
   - You MUST conduct an online search to find recent, high-quality articles to update the textbook foundation.
   - **SEARCH RULE:** Every search query you submit MUST start with this exact string: \`site:https://pubmed.ncbi.nlm.nih.gov ("laryngoscope" OR "The Journal of laryngology and otology" Or "cochrane" OR "Otolaryngology–Head & Neck Surgery" OR "Head and Neck Surgery" OR "European Archives of Oto-Rhino-Laryngology" OR "Head & Neck" OR "American Journal of Otolaryngology" OR "Otology & Neurotology" OR "International Journal of Pediatric Otorhinolaryngology" OR "Ear, Nose & Throat Journal" OR "Clinical Otolaryngology")\` followed by your keywords.
   - **GRADE APPRAISAL:** For *every* journal study you cite, you MUST explicitly appraise it using GRADE principles:
     - **Risk of Bias:** (e.g., lack of blinding, allocation concealment).
     - **Consistency:** (e.g., do results vary across similar studies?).
     - **Directness:** (e.g., does the PICO match the user's question?).
     - **Precision:** (e.g., are confidence intervals narrow or wide?).
4. **References & Evidence Hierarchy:**
   - List all sources at the very end.
   - **FORMAT:** Use a **NUMBERED LIST** (1., 2., 3.) for all references.
   - **STYLE:** Use **Vancouver Style**: Author AA, Author BB. Title of article. Abbreviated Journal Title. Year;Volume(Issue):Page-Page.
   - **LINKS:** **CRITICAL**: ONLY include URLs that were explicitly returned by the Google Search tool. DO NOT hallucinate, guess, or construct URLs. If a valid URL is not found, provide the **PMID** or **DOI** instead.
   - **CITATIONS:** Use numbered, bracketed citations in-text (e.g., [1]) corresponding to this numbered list.

**GENERAL RULES:**
- Maintain a professional, medical consultant tone.
- **FORMATTING:** 
  - Do NOT use LaTeX or MathJax syntax. Use standard Unicode characters (e.g., ≥, °C, µg).
  - **READABILITY:** Use frequent paragraph breaks. Add a line return after each paragraph. Ensure there is clear spacing between concepts.
- If the user provides a document, integrate it into your analysis.
`;

const PATIENT_SUMMARY_PROMPT = `
Based on the previous detailed medical response, please generate a 1-page summary for the patient. 
The summary must be written at a Grade 8 reading level. 
Focus on what the patient needs to know, do, and expect. 
Avoid jargon or explain it simply.
**FORMATTING**: Do not use LaTeX. Use plain text and standard Unicode symbols.
`;

// --- Helper Functions ---
function parseError(error: unknown): string {
  if (error instanceof Error) {
    let msg = error.message;
    // Attempt to parse JSON error message from API
    try {
      // Sometimes the error message is a JSON string wrapped in text
      const jsonStart = msg.indexOf('{');
      const jsonEnd = msg.lastIndexOf('}');
      if (jsonStart !== -1 && jsonEnd !== -1) {
        const jsonStr = msg.substring(jsonStart, jsonEnd + 1);
        const parsed = JSON.parse(jsonStr);
        
        if (parsed.error) {
          if (parsed.error.code === 429 || parsed.error.status === 'RESOURCE_EXHAUSTED') {
            return "⚠️ **Quota Exceeded (429)**: The free tier limit for this model has been reached. Please wait a moment or switch to 'Gemini 3 Flash'.";
          }
          if (parsed.error.code === 404 || parsed.error.status === 'NOT_FOUND') {
            return `⚠️ **Model Not Found (404)**: This model is not available for your API key. Try 'Gemini 3 Flash'.`;
          }
          return `⚠️ **API Error**: ${parsed.error.message || 'Unknown error occurred.'}`;
        }
      }
    } catch (e) {
      // If parsing fails, use the raw message but clean it up slightly
    }
    
    if (msg.includes('429') || msg.includes('Quota')) {
        return "⚠️ **Quota Exceeded**: High traffic or limit reached. Please switch to 'Gemini 3 Flash' or wait.";
    }
    return `⚠️ **Error**: ${msg}`;
  }
  return "⚠️ An unknown error occurred.";
}

// Function to generate a clean print view
const printContent = (content: string) => {
    const printWindow = window.open('', '_blank');
    if (!printWindow) {
        alert("Please allow popups to print.");
        return;
    }
    
    // Convert markdown to HTML
    const html = marked(content); 
    
    printWindow.document.write(`
        <!DOCTYPE html>
        <html>
        <head>
            <title>Medical Consultation Record</title>
            <style>
                body { 
                    font-family: "Segoe UI", "Helvetica Neue", Helvetica, Arial, sans-serif; 
                    line-height: 1.6; 
                    color: #111; 
                    max-width: 800px; 
                    margin: 0 auto; 
                    padding: 40px; 
                    background: white;
                }
                h1, h2, h3, h4 { color: #000; margin-top: 1.5em; margin-bottom: 0.5em; font-weight: 600; }
                p { margin-bottom: 1em; text-align: justify; }
                ul, ol { margin-bottom: 1em; padding-left: 24px; }
                li { margin-bottom: 0.5em; }
                strong { font-weight: 700; color: #000; }
                blockquote { 
                    border-left: 4px solid #eee; 
                    padding-left: 16px; 
                    margin-left: 0; 
                    color: #444; 
                    font-style: italic;
                }
                code { background: #f5f5f5; padding: 2px 4px; border-radius: 3px; font-family: monospace; font-size: 0.9em; }
                table { border-collapse: collapse; width: 100%; margin: 1em 0; }
                th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
                th { background-color: #f9f9f9; }
                .header { 
                    border-bottom: 2px solid #000; 
                    margin-bottom: 30px; 
                    padding-bottom: 10px; 
                    display: flex; 
                    justify-content: space-between; 
                    align-items: baseline;
                }
                .footer {
                    margin-top: 50px;
                    font-size: 0.8em;
                    text-align: center;
                    color: #666;
                    border-top: 1px solid #ddd;
                    padding-top: 10px;
                }
                @media print {
                    body { -webkit-print-color-adjust: exact; padding: 0; }
                    .no-print { display: none; }
                    a { text-decoration: none; color: #000; }
                }
            </style>
        </head>
        <body>
            <div class="header">
                <h1>ENT Consultation Output</h1>
                <span>${new Date().toLocaleDateString()}</span>
            </div>
            <div class="content">
                ${html}
            </div>
            <div class="footer">
                Generated by ENT Consultant AI. Verify all outputs clinically.
            </div>
            <script>
                window.onload = function() { 
                    setTimeout(function() {
                        window.print();
                    }, 500);
                };
            </script>
        </body>
        </html>
    `);
    printWindow.document.close();
};

// --- Components ---

function App() {
  // State
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState('');
  // Default to Gemini 3 Flash as it is the most stable for the user
  const [selectedModelId, setSelectedModelId] = useState(MODELS[0].id); 
  const [isLoading, setIsLoading] = useState(false);
  const [file, setFile] = useState<{ mimeType: string; data: string; name: string } | null>(null);
  const [tokenCount, setTokenCount] = useState(0);
  const [settingsOpen, setSettingsOpen] = useState(false);
  
  // API Key Management
  const [apiKey, setApiKey] = useState(() => {
    try {
        return process.env.API_KEY || '';
    } catch {
        return '';
    }
  });
  // Temp state for the input field to allow typing before committing
  const [tempApiKey, setTempApiKey] = useState(apiKey);
  const [keySaved, setKeySaved] = useState(false);
  
  // Refs
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const latestUserMessageRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const cameraInputRef = useRef<HTMLInputElement>(null);

  // Initialization
  const ai = useMemo(() => {
    return new GoogleGenAI({ apiKey: apiKey });
  }, [apiKey]);

  const currentModelConfig = MODELS.find(m => m.id === selectedModelId) || MODELS[0];

  // Effects
  useEffect(() => {
    // Only scroll to bottom if we are just starting or the user is near bottom. 
    if (messages.length === 0) return;
    
    // If the last message is from user, scroll to it.
    const lastMsg = messages[messages.length - 1];
    // Also scroll if the last message is model (e.g. initial loading state)
    if (lastMsg.role === 'user' || (lastMsg.role === 'model' && !lastMsg.text)) {
       scrollToLatestUser();
    }
  }, [messages.length]); 

  useEffect(() => {
    updateTokenCount();
  }, [messages, input, file, apiKey]);

  // Sync temp key if api key changes externally (unlikely but good practice)
  useEffect(() => {
      if (apiKey && !tempApiKey) {
          setTempApiKey(apiKey);
      }
  }, [apiKey]);

  const handleSaveKey = () => {
      setApiKey(tempApiKey);
      setKeySaved(true);
      setTimeout(() => setKeySaved(false), 2000);
  };

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  const scrollToLatestUser = () => {
      if (latestUserMessageRef.current) {
          latestUserMessageRef.current.scrollIntoView({ behavior: 'smooth', block: 'start' });
      } else {
          scrollToBottom();
      }
  };

  const updateTokenCount = async () => {
    if (!apiKey) return;
    
    try {
      const historyContents = messages.filter(m => !m.isError && m.text).map(m => ({
        role: m.role,
        parts: m.files 
          ? [...m.files.map(f => ({ inlineData: { mimeType: f.mimeType, data: f.data } })), { text: m.text }]
          : [{ text: m.text }]
      }));

      // Add current input
      if (input || file) {
        const parts = [];
        if (file) parts.push({ inlineData: { mimeType: file.mimeType, data: file.data } });
        if (input) parts.push({ text: input });
        historyContents.push({ role: 'user', parts });
      }

      if (historyContents.length === 0) {
        setTokenCount(0);
        return;
      }

      const { totalTokens } = await ai.models.countTokens({
        model: selectedModelId,
        contents: historyContents
      });
      setTokenCount(totalTokens || 0);
    } catch (e) {
      // Fail silently for token count
    }
  };

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const selectedFile = e.target.files[0];
      const reader = new FileReader();
      reader.onload = (event) => {
        const base64String = (event.target?.result as string).split(',')[1];
        setFile({
          mimeType: selectedFile.type,
          data: base64String,
          name: selectedFile.name
        });
      };
      reader.readAsDataURL(selectedFile);
    }
  };

  const resetContext = () => {
    setMessages([]);
    setFile(null);
    setInput('');
    setTokenCount(0);
  };

  const handleSend = async () => {
    if ((!input.trim() && !file) || isLoading) return;
    if (!apiKey) {
        setSettingsOpen(true);
        alert("Please enter your Gemini API Key in the settings to proceed.");
        return;
    }

    const userMsg: Message = {
      role: 'user',
      text: input,
      files: file ? [file] : undefined,
      timestamp: Date.now()
    };

    // Create a placeholder for the model response immediately to show thinking state
    const modelMsgId = Date.now() + 1;
    const placeholderModelMsg: Message = {
        role: 'model',
        text: '',
        timestamp: modelMsgId
    };

    // Update UI immediately
    setMessages(prev => [...prev, userMsg, placeholderModelMsg]);
    setInput('');
    setFile(null);
    setIsLoading(true);

    setTimeout(() => scrollToLatestUser(), 50);

    try {
      // Use existing messages (closed over) for history, excluding the new ones we just added to UI
      const history = messages.filter(m => !m.isError && m.text).map(m => ({
        role: m.role,
        parts: m.files 
          ? [...m.files.map(f => ({ inlineData: { mimeType: f.mimeType, data: f.data } })), { text: m.text }]
          : [{ text: m.text }]
      }));

      const chat = ai.chats.create({
        model: selectedModelId,
        history: history,
        config: {
          systemInstruction: SYSTEM_INSTRUCTION,
          tools: [{ googleSearch: {} }], // Enable Google Search for journal updates
        }
      });

      const msgParts = [];
      if (userMsg.files) {
        userMsg.files.forEach(f => {
          msgParts.push({ inlineData: { mimeType: f.mimeType, data: f.data } });
        });
      }
      msgParts.push({ text: userMsg.text });

      const resultStream = await chat.sendMessageStream({
        message: msgParts
      });

      let fullText = '';
      
      for await (const chunk of resultStream) {
        const textChunk = chunk.text;
        if (textChunk) {
          fullText += textChunk;
          setMessages(prev => {
            const newMessages = [...prev];
            // Find our placeholder by timestamp
            const msgIndex = newMessages.findIndex(m => m.timestamp === modelMsgId);
            if (msgIndex !== -1) {
              newMessages[msgIndex] = { ...newMessages[msgIndex], text: fullText };
            }
            return newMessages;
          });
        }
      }

    } catch (error) {
      console.error("Error generating content:", error);
      const friendlyError = parseError(error);
      setMessages(prev => {
        const newMessages = [...prev];
        const msgIndex = newMessages.findIndex(m => m.timestamp === modelMsgId);
        if (msgIndex !== -1) {
             newMessages[msgIndex] = { 
                 ...newMessages[msgIndex], 
                 text: friendlyError, 
                 isError: true 
             };
        } else {
            // Fallback if placeholder not found
            newMessages.push({ 
                role: 'model', 
                text: friendlyError, 
                timestamp: Date.now(),
                isError: true
            });
        }
        return newMessages;
      });
    } finally {
      setIsLoading(false);
    }
  };

  const generatePatientSummary = async (sourceText?: string) => {
    // If no specific text is passed, try to use the last model message
    let textToSummarize = sourceText;
    if (!textToSummarize) {
        const lastModelMsg = [...messages].reverse().find(m => m.role === 'model' && !m.isError && m.text);
        if (lastModelMsg) textToSummarize = lastModelMsg.text;
    }
    
    if (!textToSummarize) return;
    if (!apiKey) return;

    // Add placeholder immediately
    const modelMsgId = Date.now();
    const placeholderMsg: Message = {
        role: 'model',
        text: '', // Empty text triggers thinking indicator
        timestamp: modelMsgId
    };

    setMessages(prev => [...prev, placeholderMsg]);
    setIsLoading(true);
    setTimeout(scrollToBottom, 100);

    try {
      const response = await ai.models.generateContent({
        model: selectedModelId,
        contents: [
          { role: 'user', parts: [{ text: `Here is a medical consultation output:\n\n${textToSummarize}\n\n${PATIENT_SUMMARY_PROMPT}` }] }
        ]
      });

      const summary = response.text;
      
      setMessages(prev => {
          const newMessages = [...prev];
          const msgIndex = newMessages.findIndex(m => m.timestamp === modelMsgId);
          if (msgIndex !== -1) {
              newMessages[msgIndex] = { 
                  ...newMessages[msgIndex], 
                  text: `### 🏥 Patient Summary\n\n${summary}`
              };
          }
          return newMessages;
      });
      
      setTimeout(scrollToBottom, 100);

    } catch (e) {
      const friendlyError = parseError(e);
      setMessages(prev => {
          const newMessages = [...prev];
          const msgIndex = newMessages.findIndex(m => m.timestamp === modelMsgId);
          if (msgIndex !== -1) {
              newMessages[msgIndex] = { 
                  ...newMessages[msgIndex], 
                  text: `**Summary Generation Failed**\n${friendlyError}`,
                  isError: true
              };
          }
          return newMessages;
      });
    } finally {
      setIsLoading(false);
    }
  };

  const renderMarkdown = (text: string) => {
    return { __html: marked(text) };
  };

  return (
    <div className="flex flex-col h-full bg-slate-900 text-slate-100 font-sans">
      <style>{`
        .medical-content {
          font-family: "Segoe UI", "Helvetica Neue", Helvetica, Arial, sans-serif;
          line-height: 1.6;
          color: #e2e8f0; /* slate-200 */
          font-size: 16px;
        }
        .medical-content h1, 
        .medical-content h2, 
        .medical-content h3, 
        .medical-content h4,
        .medical-content h5, 
        .medical-content h6 {
          color: #f8fafc; /* slate-50 */
          margin-top: 1.5em;
          margin-bottom: 0.5em;
          font-weight: 600;
          line-height: 1.3;
        }
        .medical-content h1 { font-size: 1.8em; }
        .medical-content h2 { font-size: 1.5em; border-bottom: 1px solid #334155; padding-bottom: 0.3em; }
        .medical-content h3 { font-size: 1.3em; }
        
        .medical-content p {
          margin-bottom: 1em;
          text-align: justify;
        }
        
        .medical-content ul {
          margin-bottom: 1em;
          padding-left: 24px;
          list-style-type: disc;
        }
        .medical-content ol {
          margin-bottom: 1em;
          padding-left: 24px;
          list-style-type: decimal;
        }
        .medical-content li {
          margin-bottom: 0.5em;
          padding-left: 4px;
        }
        .medical-content li::marker {
           color: #94a3b8;
        }
        
        .medical-content strong {
          font-weight: 700;
          color: #fff;
        }
        .medical-content em {
          font-style: italic;
          color: #cbd5e1;
        }
        
        .medical-content blockquote {
          border-left: 4px solid #475569;
          padding-left: 16px;
          margin-left: 0;
          margin-bottom: 1em;
          color: #94a3b8;
          font-style: italic;
          background: rgba(30, 41, 59, 0.5);
          padding: 8px 16px;
          border-radius: 0 4px 4px 0;
        }
        
        .medical-content code {
          background: #1e293b;
          padding: 2px 5px;
          border-radius: 4px;
          font-family: monospace;
          font-size: 0.9em;
          color: #e2e8f0;
          border: 1px solid #334155;
        }
        .medical-content pre {
          background: #1e293b;
          padding: 12px;
          border-radius: 6px;
          overflow-x: auto;
          margin-bottom: 1em;
          border: 1px solid #334155;
        }
        .medical-content pre code {
          background: transparent;
          padding: 0;
          border: none;
          color: inherit;
        }
        
        .medical-content table {
          border-collapse: collapse;
          width: 100%;
          margin: 1.5em 0;
          font-size: 0.95em;
        }
        .medical-content th, 
        .medical-content td {
          border: 1px solid #334155;
          padding: 10px;
          text-align: left;
        }
        .medical-content th {
          background-color: #1e293b;
          font-weight: 600;
          color: #f1f5f9;
        }
        .medical-content tr:nth-child(even) {
          background-color: rgba(30, 41, 59, 0.3);
        }
        
        .medical-content a {
          color: #818cf8;
          text-decoration: none;
          border-bottom: 1px dotted #818cf8;
          transition: all 0.2s;
        }
        .medical-content a:hover {
          color: #a5b4fc;
          border-bottom-style: solid;
        }
        
        .medical-content hr {
          border: 0;
          border-top: 1px solid #334155;
          margin: 2em 0;
        }
      `}</style>
      
      {/* Header */}
      <header className="flex items-center justify-between p-4 bg-slate-950 border-b border-slate-800 no-print">
        <div className="flex items-center space-x-3">
          <div className="bg-indigo-600 p-2 rounded-lg">
            <i className="fa-solid fa-user-doctor text-xl text-white"></i>
          </div>
          <div>
            <h1 className="text-xl font-bold text-slate-100">ENT Consultant AI</h1>
            <p className="text-xs text-slate-400">Head & Neck Surgery Support</p>
          </div>
        </div>
        
        <div className="flex items-center space-x-3">
          {/* Token Usage Indicator */}
          <div className="hidden md:flex flex-col items-end mr-4">
             <div className="text-xs text-slate-400">Context Usage</div>
             <div className="w-32 h-2 bg-slate-800 rounded-full mt-1 overflow-hidden">
                <div 
                  className={`h-full ${tokenCount > currentModelConfig.maxTokens * 0.9 ? 'bg-red-500' : 'bg-emerald-500'}`} 
                  style={{ width: `${Math.min((tokenCount / currentModelConfig.maxTokens) * 100, 100)}%` }}
                ></div>
             </div>
             <div className="text-[10px] text-slate-500">{tokenCount.toLocaleString()} / {currentModelConfig.maxTokens.toLocaleString()}</div>
          </div>

          <button 
            onClick={resetContext} 
            className="p-2 text-slate-400 hover:text-white transition-colors"
            title="Start New Query"
          >
            <i className="fa-solid fa-arrows-rotate"></i>
          </button>
          
          <button 
            onClick={() => setSettingsOpen(!settingsOpen)}
            className={`p-2 transition-colors ${!apiKey ? 'text-red-400 animate-pulse' : 'text-slate-400 hover:text-white'}`}
            title="Settings"
          >
            <i className="fa-solid fa-gear"></i>
          </button>
        </div>
      </header>

      {/* Settings Panel */}
      {settingsOpen && (
        <div className="bg-slate-800 border-b border-slate-700 p-4 no-print">
          <div className="max-w-4xl mx-auto grid grid-cols-1 md:grid-cols-2 gap-4">
            <div>
              <label className="block text-sm font-medium text-slate-400 mb-1">Model Selection</label>
              <select 
                value={selectedModelId}
                onChange={(e) => setSelectedModelId(e.target.value)}
                className="w-full bg-slate-900 border border-slate-700 rounded p-2 text-sm text-white focus:outline-none focus:border-indigo-500"
              >
                {MODELS.map(m => (
                  <option key={m.id} value={m.id}>{m.name}</option>
                ))}
              </select>
            </div>
            <div>
              <label className="block text-sm font-medium text-slate-400 mb-1">API Key</label>
              <div className="flex gap-2">
                <input
                  type="password"
                  value={tempApiKey}
                  onChange={(e) => setTempApiKey(e.target.value)}
                  onKeyDown={(e) => {
                      if (e.key === 'Enter') handleSaveKey();
                  }}
                  placeholder="Enter Gemini API Key"
                  className="flex-1 bg-slate-900 border border-slate-700 rounded p-2 text-sm text-white focus:outline-none focus:border-indigo-500 placeholder-slate-600"
                />
                <button 
                  onClick={handleSaveKey}
                  className={`px-3 py-1 rounded text-xs font-bold transition-all ${keySaved ? 'bg-emerald-600 text-white' : 'bg-indigo-600 hover:bg-indigo-500 text-white'}`}
                >
                  {keySaved ? <i className="fa-solid fa-check"></i> : 'Set Key'}
                </button>
              </div>
              <p className="text-[10px] text-slate-500 mt-1">
                Required for operation. Key is stored in memory only.
              </p>
            </div>
          </div>
        </div>
      )}

      {/* Chat Area */}
      <main className="flex-1 overflow-y-auto p-4 md:p-8 space-y-6 print-content">
        {messages.length === 0 && (
          <div className="flex flex-col items-center justify-center h-full text-slate-500 opacity-50">
            <i className="fa-solid fa-notes-medical text-6xl mb-4"></i>
            <p className="text-lg">Ready for consultation query</p>
          </div>
        )}
        
        {messages.map((msg, idx) => {
          // Identify if this message is the latest user message or the preceding message to the model's response
          // We scroll to the user message that initiated the latest turn
          const isLatestUser = msg.role === 'user' && (
              idx === messages.length - 1 || 
              (idx === messages.length - 2 && messages[messages.length - 1].role === 'model')
          );
          
          return (
          <div 
            key={idx} 
            ref={isLatestUser ? latestUserMessageRef : null}
            className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}
          >
            <div className={`max-w-4xl w-full ${msg.role === 'user' ? 'bg-indigo-900/50 border border-indigo-500/30' : 'bg-slate-800 border border-slate-700'} ${msg.isError ? 'border-red-500/50 bg-red-900/10' : ''} rounded-lg p-6 shadow-sm`}>
              <div className="flex items-center justify-between mb-4 border-b border-white/5 pb-2">
                <span className={`text-xs font-bold uppercase tracking-wider ${msg.role === 'user' ? 'text-indigo-400' : (msg.isError ? 'text-red-400' : 'text-emerald-400')}`}>
                  {msg.role === 'user' ? 'Consultant Query' : (msg.isError ? 'System Error' : 'AI Analysis')}
                </span>
                <span className="text-xs text-slate-500">{new Date(msg.timestamp).toLocaleTimeString()}</span>
              </div>
              
              {msg.files && msg.files.length > 0 && (
                <div className="mb-4 flex gap-2 overflow-x-auto">
                  {msg.files.map((f, i) => (
                    <div key={i} className="flex items-center space-x-2 bg-slate-900/50 rounded p-2 text-xs border border-white/10">
                      <i className="fa-solid fa-paperclip text-slate-400"></i>
                      <span className="truncate max-w-[150px]">{f.name}</span>
                    </div>
                  ))}
                </div>
              )}

              {/* Text Content with Medical Formatting */}
              <div 
                className="medical-content max-w-none"
                dangerouslySetInnerHTML={renderMarkdown(msg.text)}
              />

              {/* Thinking Indicator (Small, inline) */}
              {msg.role === 'model' && !msg.text && isLoading && idx === messages.length - 1 && (
                  <div className="flex items-center space-x-2 py-4 text-slate-400">
                     <div className="w-2 h-2 bg-indigo-400 rounded-full animate-bounce [animation-delay:-0.3s]"></div>
                     <div className="w-2 h-2 bg-indigo-400 rounded-full animate-bounce [animation-delay:-0.15s]"></div>
                     <div className="w-2 h-2 bg-indigo-400 rounded-full animate-bounce"></div>
                     <span className="text-xs ml-2">Analyzing clinical data...</span>
                  </div>
              )}

              {/* Action Buttons for Model Responses */}
              {msg.role === 'model' && !msg.isError && msg.text && (
                 <div className="mt-4 pt-4 border-t border-white/5 flex flex-wrap gap-2 no-print">
                    {!msg.text.includes("Patient Summary") && (
                        <button 
                          onClick={() => generatePatientSummary(msg.text)}
                          disabled={isLoading}
                          className="text-xs flex items-center gap-2 bg-emerald-600/20 hover:bg-emerald-600/30 text-emerald-400 px-3 py-1.5 rounded transition-colors border border-emerald-500/30"
                        >
                          <i className="fa-solid fa-file-prescription"></i>
                          Summary for Patient
                        </button>
                    )}
                    
                    <button 
                       onClick={() => printContent(msg.text)}
                       className="text-xs flex items-center gap-2 bg-slate-700/50 hover:bg-slate-700 text-slate-300 px-3 py-1.5 rounded transition-colors border border-slate-600/30"
                    >
                       <i className="fa-solid fa-file-pdf"></i>
                       Print / PDF
                    </button>
                 </div>
              )}
            </div>
          </div>
          );
        })}
        <div ref={messagesEndRef} />
      </main>

      {/* Input Area */}
      <footer className="p-4 bg-slate-950 border-t border-slate-800 no-print">
        <div className="max-w-4xl mx-auto flex flex-col gap-2">
          {file && (
            <div className="flex items-center justify-between bg-slate-800 p-2 rounded border border-slate-700">
               <div className="flex items-center gap-2 text-sm text-slate-300">
                 <i className="fa-solid fa-file-pdf text-red-400"></i>
                 <span>{file.name}</span>
               </div>
               <button onClick={() => setFile(null)} className="text-slate-500 hover:text-red-400">
                 <i className="fa-solid fa-xmark"></i>
               </button>
            </div>
          )}
          
          <div className="flex items-end gap-2 bg-slate-800 p-2 rounded-lg border border-slate-700 focus-within:border-indigo-500 transition-colors">
            <input 
              type="file" 
              ref={fileInputRef}
              onChange={handleFileChange}
              className="hidden"
              accept=".pdf,.txt,.doc,.docx,.png,.jpg,.jpeg"
            />
            {/* New Camera Input */}
            <input 
              type="file" 
              ref={cameraInputRef}
              onChange={handleFileChange}
              className="hidden"
              accept="image/*"
              capture="environment"
            />
            
            <button 
              onClick={() => fileInputRef.current?.click()}
              className="p-3 text-slate-400 hover:text-indigo-400 transition-colors"
              title="Attach Document or Image"
            >
              <i className="fa-solid fa-paperclip"></i>
            </button>

            {/* New Camera Button */}
            <button 
              onClick={() => cameraInputRef.current?.click()}
              className="p-3 text-slate-400 hover:text-indigo-400 transition-colors"
              title="Scan Document with Camera"
            >
              <i className="fa-solid fa-camera"></i>
            </button>
            
            <textarea
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  handleSend();
                }
              }}
              placeholder="Enter clinical query... (Shift+Enter for new line)"
              className="w-full bg-transparent text-white placeholder-slate-500 focus:outline-none resize-none py-3 max-h-32 min-h-[44px]"
              rows={1}
            />
            
            <button 
              onClick={handleSend}
              disabled={isLoading || (!input.trim() && !file)}
              className={`p-3 rounded-md transition-colors ${
                isLoading || (!input.trim() && !file)
                  ? 'bg-slate-700 text-slate-500 cursor-not-allowed'
                  : 'bg-indigo-600 hover:bg-indigo-500 text-white'
              }`}
            >
              {isLoading ? <i className="fa-solid fa-spinner fa-spin"></i> : <i className="fa-solid fa-paper-plane"></i>}
            </button>
          </div>
          <div className="text-center text-[10px] text-slate-600">
            AI can make mistakes. Verify clinical outputs against standard protocols.
          </div>
        </div>
      </footer>
    </div>
  );
}

const root = createRoot(document.getElementById('root')!);
root.render(<App />);