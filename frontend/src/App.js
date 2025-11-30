import React, { useState, useEffect, useRef } from 'react';
import axios from 'axios';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import './App.css';

function App() {
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState([
    { 
      sender: "bot", 
      text: "Hello! I am your Maritime AI Assistant. Ask me about SIRE 2.0 or upload a document."
    }
  ]);
  const [isLoading, setIsLoading] = useState(false);
  const [sessionId] = useState("user-" + Math.random().toString(36).substr(2, 9));
  const messagesEndRef = useRef(null);

  // Auto-scroll
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isLoading]);

  const sendMessage = async () => {
    if (!input.trim()) return;

    const userMessage = { sender: "user", text: input };
    setMessages((prev) => [...prev, userMessage]);
    setInput("");
    setIsLoading(true);

    try {
      const response = await axios.post("http://localhost:8000/chat", {
        message: input,
        session_id: sessionId
      });

      // Backend returns { response: "text", sources: ["doc1", "doc2"] }
      const botResponse = { 
        sender: "bot", 
        text: response.data.response,
        sources: response.data.sources || [] // Handle sources if they exist
      };
      
      setMessages((prev) => [...prev, botResponse]);
    } catch (error) {
      console.error("Error:", error);
      const errorMsg = { sender: "bot", text: "⚠️ Error connecting to server." };
      setMessages((prev) => [...prev, errorMsg]);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="app-container">
      {/* --- HEADER --- */}
      <header className="chat-header">
        <div className="header-title">
          <h1>🤖 Multi-Modal RAG Chatbot</h1>
          <div className="header-subtitle">Ask questions about your documents with AI</div>
        </div>
        <div className="status-badge">
          <span className="status-dot"></span> Ready • 25 docs
        </div>
      </header>

      <div className="main-layout">
        {/* --- SIDEBAR --- */}
        <aside className="sidebar">
          <div className="sidebar-section">
            <h3>Documents</h3>
            <button className="upload-btn">
              📁 Upload Document
            </button>
            <div className="doc-stats">
              25 documents uploaded
            </div>
          </div>

          <div className="sidebar-section">
            <h3>Chat History</h3>
            <button className="icon-btn" style={{width: '100%', textAlign: 'left', marginBottom: '10px'}}>
              🗑️ Clear History
            </button>
            <div className="history-list">
              <div className="history-item">Q: brief about inspection...</div>
              <div className="history-item">Q: how are you doing...</div>
              <div className="history-item">Q: what is sire2.0...</div>
            </div>
          </div>

          <div className="sidebar-section">
            <h3>Settings</h3>
            <div className="settings-list">
              <label><input type="checkbox" /> Enable Text-to-Speech</label>
              <label><input type="checkbox" defaultChecked /> Auto-play Audio</label>
              <label><input type="checkbox" /> Speed Mode (Fast)</label>
            </div>
          </div>
        </aside>

        {/* --- CHAT AREA --- */}
        <main className="chat-area">
          <div className="messages-container">
            {messages.map((msg, idx) => (
              <div key={idx} className={`message-wrapper ${msg.sender}`}>
                <div className="message-bubble">
                  {/* Markdown Text */}
                  <ReactMarkdown remarkPlugins={[remarkGfm]}>
                    {msg.text}
                  </ReactMarkdown>

                  {/* Sources Section (Only for Bot) */}
                  {msg.sender === "bot" && msg.sources && msg.sources.length > 0 && (
                    <div className="sources-container">
                      <div className="sources-title">📚 Sources:</div>
                      {msg.sources.map((src, i) => (
                        <span key={i} className="source-item">
                          📄 {src}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            ))}
            
            {isLoading && (
              <div className="message-wrapper bot">
                <div className="message-bubble" style={{fontStyle: 'italic', color: '#ccc'}}>
                  Analyzing documents...
                </div>
              </div>
            )}
            <div ref={messagesEndRef} />
          </div>

          {/* Input Area */}
          <div className="input-area">
            <input 
              className="chat-input"
              value={input} 
              onChange={(e) => setInput(e.target.value)} 
              onKeyPress={(e) => e.key === 'Enter' && sendMessage()}
              placeholder="Type your question... or use the mic button to speak!"
              disabled={isLoading}
            />
            <button className="icon-btn">🎤</button>
            <button className="send-btn" onClick={sendMessage} disabled={isLoading}>
              Send ➔
            </button>
          </div>
        </main>
      </div>
    </div>
  );
}

export default App;