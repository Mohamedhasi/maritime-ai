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

      const botResponse = { 
        sender: "bot", 
        text: response.data.response,
        sources: response.data.sources || [],
        images: response.data.images || [] 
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

  // Helper to reset chat
  const clearHistory = () => {
    setMessages([{ 
      sender: "bot", 
      text: "History cleared. How can I help you now?"
    }]);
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
          <span className="status-dot"></span> Ready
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
            <button 
              className="icon-btn" 
              style={{width: '100%', textAlign: 'left', marginBottom: '10px'}}
              onClick={clearHistory}
            >
              🗑️ Clear History
            </button>
            
            {/* DYNAMIC HISTORY LIST */}
            <div className="history-list">
              {messages
                .filter(msg => msg.sender === "user") // Only show User questions
                .map((msg, idx) => (
                  <div key={idx} className="history-item" title={msg.text}>
                    {/* Show first 25 chars of question */}
                    Q: {msg.text.length > 25 ? msg.text.substring(0, 25) + "..." : msg.text}
                  </div>
                ))
              }
              {messages.filter(msg => msg.sender === "user").length === 0 && (
                <div style={{color: '#888', fontSize: '0.85rem', fontStyle: 'italic', padding: '5px'}}>
                  No questions yet...
                </div>
              )}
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
                  <ReactMarkdown remarkPlugins={[remarkGfm]}>
                    {msg.text}
                  </ReactMarkdown>

                  {/* --- IMAGE DISPLAY --- */}
                  {msg.sender === "bot" && msg.images && msg.images.length > 0 && (
                    <div style={{ marginTop: "15px", display: "flex", flexDirection: "column", gap: "15px" }}>
                      {msg.images.map((imgObj, i) => (
                        <div key={i} style={{ 
                          border: "1px solid #445", 
                          borderRadius: "8px", 
                          overflow: "hidden", 
                          backgroundColor: "#1e293b" 
                        }}>
                          <img 
                            src={imgObj.data} 
                            alt="Retrieved Context" 
                            style={{ 
                              width: "100%", 
                              maxHeight: "300px",
                              objectFit: "contain",
                              cursor: "pointer",
                              backgroundColor: "#000",
                              display: "block"
                            }} 
                            onClick={() => window.open(imgObj.data, '_blank')} 
                          />
                          {imgObj.caption && (
                            <div style={{ 
                              padding: "8px 12px", 
                              fontSize: "0.85rem", 
                              color: "#e0e0e0", 
                              borderTop: "1px solid #445",
                              fontStyle: "italic",
                              backgroundColor: "#2b3e50"
                            }}>
                              <strong>Analysis:</strong> {imgObj.caption}
                            </div>
                          )}
                        </div>
                      ))}
                    </div>
                  )}

                  {/* Sources Section */}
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