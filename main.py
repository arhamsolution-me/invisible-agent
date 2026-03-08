import sys
import os
import threading
import ctypes
from pathlib import Path
import numpy as np

# --- CRITICAL FIX: NumPy compatibility for SpeechRecognition ---
if not hasattr(np, 'fromstring'):
    np.fromstring = np.frombuffer
    print("DEBUG: NumPy fromstring monkey-patch applied at startup.")

import speech_recognition as sr
from groq import Groq
from dotenv import load_dotenv
import markdown
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLineEdit, QTextEdit, QPushButton, 
                             QLabel, QFrame, QSizeGrip, QFileDialog, QStackedWidget, QPlainTextEdit)
from PyQt6.QtCore import Qt, QPoint, QSize, pyqtSignal, QObject, pyqtSlot, QTimer
from vector_store import VectorStoreService
from config import LEARNING_DATA_DIR

# Load environment variables
load_dotenv()
print("CORTEX AGENT: v3.1 (Llama 4 Vision Optimized) Starting...")

# --- Privacy Constants (Windows API) ---
WDA_EXCLUDEFROMCAPTURE = 0x00000011

class WorkerSignals(QObject):
    """Signals for background workers."""
    text_received = pyqtSignal(str)
    ai_response = pyqtSignal(str)
    status_changed = pyqtSignal(str)
    error_occurred = pyqtSignal(str)
    finished = pyqtSignal()

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        # --- Internal Setup ---
        self.vector_service = VectorStoreService(
            db_dir=Path("./database/vector_store"),
            learning_dir=Path("./database/learning_data")
        )

        # --- Window Properties ---
        self.setWindowFlags(Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowSystemMenuHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.resize(1000, 700)
        self.setMinimumSize(500, 400)

        # --- Screen Capture Protection ---
        try:
            hwnd = self.winId().__int__()
            ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
        except: pass

        # --- AI Client Setup ---
        self.api_key = os.getenv("GROQ_API_KEY")
        self.client = Groq(api_key=self.api_key) if self.api_key else None

        # --- Internal State ---
        self.signals = WorkerSignals()
        self.chat_messages = [] # Session history

        # --- UI Construction ---
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.main_layout = QVBoxLayout(self.central_widget)
        self.main_layout.setContentsMargins(10, 10, 10, 10)

        # Container
        self.bg_container = QFrame()
        self.bg_container.setObjectName("bg_container")
        self.bg_container.setStyleSheet("QFrame#bg_container { background-color: rgba(15, 45, 110, 215); border: 1px solid rgba(130, 210, 255, 130); border-radius: 25px; }")
        self.container_layout = QVBoxLayout(self.bg_container)
        self.container_layout.setContentsMargins(20, 15, 20, 20)
        self.main_layout.addWidget(self.bg_container)

        # Header
        header_layout = QHBoxLayout()
        title = QLabel("Cortex AI v2 (Groq Enabled)")
        title.setStyleSheet("color: white; font-size: 18px; font-weight: bold;")
        
        # Brain/Knowledge Button
        self.brain_btn = QPushButton("\U0001F9E0 Knowledge")
        self.brain_btn.setStyleSheet("""
            QPushButton { background: rgba(0, 255, 209, 0.1); color: #00FFD1; padding: 5px 15px; border-radius: 12px; font-weight: bold; border: 1px solid rgba(0, 255, 209, 0.3); }
            QPushButton:hover { background: rgba(0, 255, 209, 0.2); }
        """)
        self.brain_btn.clicked.connect(self.switch_to_knowledge)
        header_layout.addWidget(self.brain_btn)

        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(10)
        btn_style = "QPushButton { background: rgba(255,255,255,0.1); color: white; border-radius: 12px; width: 24px; height: 24px; font-weight: bold; } QPushButton:hover { background: rgba(255,255,255,0.2); }"
        
        self.btn_min = QPushButton("\u2212")
        self.btn_max = QPushButton("\u25FD")
        self.btn_close = QPushButton("\u2715")
        for b in [self.btn_min, self.btn_max, self.btn_close]: b.setStyleSheet(btn_style)
        self.btn_close.setStyleSheet(btn_style + "QPushButton:hover { background: rgba(255, 50, 50, 0.8); }")
        
        self.btn_min.clicked.connect(self.showMinimized)
        self.btn_max.clicked.connect(self.toggle_maximize)
        self.btn_close.clicked.connect(self.close)

        btn_layout.addWidget(self.btn_min); btn_layout.addWidget(self.btn_max); btn_layout.addWidget(self.btn_close)
        header_layout.addStretch(); header_layout.addLayout(btn_layout)
        self.container_layout.addLayout(header_layout)

        # --- Stacked Widget (Pages) ---
        self.pages = QStackedWidget()
        self.container_layout.addWidget(self.pages)

        # PAGE 1: CHAT
        self.chat_page = QWidget()
        chat_v_layout = QVBoxLayout(self.chat_page)
        chat_v_layout.setContentsMargins(0, 0, 0, 0)
        
        self.chat_display = QTextEdit()
        self.chat_display.setReadOnly(True)
        self.chat_display.setStyleSheet("background: transparent; border: none; color: #E0E0E0; font-size: 16px; line-height: 1.6;")
        chat_v_layout.addWidget(self.chat_display)

        self.status_label = QLabel("Ready")
        self.status_label.setStyleSheet("color: rgba(180, 230, 255, 200); font-size: 13px;")
        chat_v_layout.addWidget(self.status_label)

        # Input Bar for Chat
        input_frame = QFrame()
        input_frame.setStyleSheet("QFrame { background: rgba(255, 255, 255, 0.1); border: 1px solid rgba(255, 255, 255, 0.2); border-radius: 15px; }")
        input_layout = QHBoxLayout(input_frame)
        self.input_field = QLineEdit()
        self.input_field.setPlaceholderText("Ask AI something...")
        self.input_field.setStyleSheet("background: transparent; border: none; color: white; font-size: 15px; height: 35px;")
        self.input_field.returnPressed.connect(self.process_manual_input)
        
        self.voice_btn = QPushButton("\U0001F399")
        self.voice_btn.setStyleSheet("QPushButton { background: rgba(74, 144, 226, 0.2); border-radius: 18px; color: #4A90E2; font-size: 18px; min-width: 38px; min-height: 38px; }")
        self.voice_btn.clicked.connect(self.start_voice_task)
        
        input_layout.addWidget(self.input_field)
        input_layout.addWidget(self.voice_btn)
        chat_v_layout.addWidget(input_frame)

        # PAGE 2: KNOWLEDGE BASE
        self.knowledge_page = QWidget()
        kn_layout = QVBoxLayout(self.knowledge_page)
        
        kn_title = QLabel("\U0001F9E0 Teach AI New Things")
        kn_title.setStyleSheet("color: #00FFD1; font-size: 20px; font-weight: bold; margin-bottom: 10px;")
        kn_layout.addWidget(kn_title)

        self.k_text_input = QPlainTextEdit()
        self.k_text_input.setPlaceholderText("Paste or type text here and click Save to teach the AI...")
        self.k_text_input.setStyleSheet("background: rgba(0,0,0,0.2); border: 1px solid rgba(0,255,209,0.2); border-radius: 10px; color: white; padding: 10px; font-size: 14px;")
        kn_layout.addWidget(self.k_text_input)

        kn_btn_row = QHBoxLayout()
        self.save_text_btn = QPushButton("\U0001F4BE Save Text to Memory")
        self.upload_file_btn = QPushButton("\U0001F4C1 Upload Document (.txt)")
        self.back_btn = QPushButton("\u2190 Back to Chat")
        
        for b in [self.save_text_btn, self.upload_file_btn, self.back_btn]:
            b.setStyleSheet("QPushButton { background: rgba(255,255,255,0.1); color: white; padding: 10px; border-radius: 10px; font-weight: bold; } QPushButton:hover { background: rgba(255,255,255,0.2); }")
        
        self.save_text_btn.setStyleSheet("QPushButton { background: rgba(0, 255, 209, 0.2); color: #00FFD1; padding: 10px; border-radius: 10px; font-weight: bold; }")
        
        self.save_text_btn.clicked.connect(self.save_manual_text)
        self.upload_file_btn.clicked.connect(self.upload_file)
        self.back_btn.clicked.connect(self.switch_to_chat)

        kn_btn_row.addWidget(self.save_text_btn)
        kn_btn_row.addWidget(self.upload_file_btn)
        kn_btn_row.addWidget(self.back_btn)
        kn_layout.addLayout(kn_btn_row)

        self.pages.addWidget(self.chat_page)
        self.pages.addWidget(self.knowledge_page)

        # Footer
        footer = QLabel("Knowledge Based Retrieval Active")
        footer.setAlignment(Qt.AlignmentFlag.AlignRight)
        footer.setStyleSheet("color: rgba(255, 255, 255, 60); font-size: 10px;")
        self.container_layout.addWidget(footer)

        # --- Safe Signal Connections (After UI is ready) ---
        self.signals.text_received.connect(self.on_voice_text)
        self.signals.ai_response.connect(self.on_ai_response)
        self.signals.status_changed.connect(self.status_label.setText)
        self.signals.error_occurred.connect(self.on_error)
        self.signals.finished.connect(self.reset_ui_state)

        self.drag_pos = None
        self.sizegrip = QSizeGrip(self)
        self.sizegrip.setStyleSheet("background: transparent;")

    def toggle_maximize(self):
        if self.isMaximized(): self.showNormal()
        else: self.showMaximized()

    # --- AI Logic ---
    def process_manual_input(self):
        text = self.input_field.text().strip()
        if not text:
            return

        # --- AUTO-MEMORY FEATURE ---
        # If user starts with "save:", "remember:", or "learn:", save to vector store immediately
        prefixes = ["save:", "remember:", "learn:", "yaad rakho:"]
        triggered_prefix = next((p for p in prefixes if text.lower().startswith(p)), None)
        
        if triggered_prefix:
            actual_text = text[len(triggered_prefix):].strip()
            if actual_text:
                self.chat_display.append(f"<b style='color:#00FFD1;'>Memory:</b> Saving '{actual_text}'...")
                success = self.vector_service.add_text(actual_text)
                if success:
                    self.chat_display.append("<div style='color:#00FFD1; margin:5px;'><b>\u2705 Saved!</b> I will use this in our conversation.</div>")
                    self.input_field.clear()
                    # Trigger a response where AI acknowledges the new memory
                    self.get_ai_response(f"I just saved this to my memory: {actual_text}. Acknowledge it briefly.")
                    return

        self.chat_display.append(f"<b style='color:#4A90E2;'>You:</b> {text}")
        self.input_field.clear()
        self.get_ai_response(text)

    def switch_to_knowledge(self):
        self.pages.setCurrentIndex(1)
        self.brain_btn.hide()

    def switch_to_chat(self):
        self.pages.setCurrentIndex(0)
        self.brain_btn.show()

    def save_manual_text(self):
        text = self.k_text_input.toPlainText().strip()
        if text:
            success = self.vector_service.add_text(text)
            if success:
                self.k_text_input.clear()
                self.status_label.setText("Brain updated successfully!")
                self.chat_display.append("<div style='color:#00FFD1; margin:10px;'><b>\u2705 Brain Updated:</b> Manual entry saved.</div>")
                QTimer.singleShot(2000, lambda: self.status_label.setText("Ready"))
            else:
                self.status_label.setText("Save failed.")

    def upload_file(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Text File", "", "Text Files (*.txt)")
        if file_path:
            self.status_label.setText("Learning from file...")
            success = self.vector_service.add_file(Path(file_path))
            if success:
                self.chat_display.append(f"<div style='color:#00FFD1; margin:10px;'><b>\u2705 Learned:</b> {Path(file_path).name}</div>")
                self.status_label.setText("Ready")
            else:
                self.status_label.setText("Failed to read file.")

    def get_ai_response(self, prompt):
        if not self.client:
            self.chat_display.append("<b style='color:red;'>Error:</b> Please add GROQ_API_KEY in .env file.")
            return
        
        # Add to session history
        self.chat_messages.append({"role": "user", "content": prompt})
        
        self.signals.status_changed.emit("AI thinking...")
        threading.Thread(target=self._ai_thread, args=(prompt,), daemon=True).start()

    def _ai_thread(self, prompt):
        try:
            # RAG: Get relevant context from files/manual entries
            # we now get more context and prioritize recent items
            context = self.vector_service.get_context(prompt, k=4)
            
            # Prepare messages with history + context
            system_msg = ("You are a direct, premium AI assistant. "
                         "Use the provided context from my knowledge base if it helps answer. "
                         "If I just learned something new, acknowledge it naturally.")
            
            if context:
                system_msg += f"\n\n[PRIORITY CONTEXT FROM BRAIN]:\n{context}"

            # History Management: Send last 8 turns (4 pairs) for better continuity
            messages_to_send = [{"role": "system", "content": system_msg}]
            messages_to_send.extend(self.chat_messages[-8:]) 

            chat_completion = self.client.chat.completions.create(
                messages=messages_to_send,
                model="llama-3.3-70b-versatile",
                temperature=0.7, # Slightly higher for more natural acknowledgement
            )
            response = chat_completion.choices[0].message.content
            
            # Save to session history
            self.chat_messages.append({"role": "assistant", "content": response})
            
            # Also save this conversation turn to long-term memory for future runs
            # But only if it's not a short acknowledgment
            if len(prompt) > 10 and len(response) > 10:
                self.vector_service.add_text(f"User: {prompt}\nAI: {response}", source="Chat History")
            
            self.signals.ai_response.emit(response)
        except Exception as e:
            self.signals.error_occurred.emit(f"AI Error: {str(e)}")
        finally:
            self.signals.finished.emit()

    @pyqtSlot(str)
    def on_ai_response(self, text):
        # Convert Markdown to HTML for beautiful formatting
        formatted_html = markdown.markdown(text, extensions=['extra', 'codehilite'])
        
        # Premium Styling for the AI Response Box
        html_response = f"""
        <div style='margin-top:20px; margin-bottom:10px; padding:15px; background-color:rgba(255,255,255,0.05); border-radius:15px; border-left: 4px solid #00FFD1;'>
            <div style='color:#00FFD1; font-size:16px; margin-bottom:8px;'>
                <b>\u2728 AI Assistant</b>
            </div>
            <div style='color:#E0E0E0; font-family: "Segoe UI"; line-height:1.5;'>
                {formatted_html}
            </div>
        </div>
        """
        self.chat_display.append(html_response)
        self.status_label.setText("Ready")

    # --- Voice & Meeting Logic ---
    def start_voice_task(self):
        self.voice_signals_active = True
        self.voice_btn.setStyleSheet("QPushButton { background: rgba(255, 71, 87, 0.5); border-radius: 18px; color: white; font-size: 18px; min-width: 38px; min-height: 38px; }")
        threading.Thread(target=self._voice_thread, daemon=True).start()

    def _voice_thread(self):
        r = sr.Recognizer()
        r.pause_threshold = 0.8
        
        try:
            with sr.Microphone() as source:
                self.signals.status_changed.emit("Listening...")
                r.adjust_for_ambient_noise(source, duration=0.5)
                audio = r.listen(source, timeout=12, phrase_time_limit=15)
            
            self.signals.status_changed.emit("Converting...")
            text = r.recognize_google(audio)
            self.signals.text_received.emit(text)
        except Exception as e:
            print(f"DEBUG: Voice error: {e}")
            self.signals.error_occurred.emit("Voice not heard.")
        finally:
            self.signals.finished.emit()

    @pyqtSlot(str)
    def on_voice_text(self, text):
        user_html = f"""
        <div style='margin-top:15px; padding:10px; background-color:rgba(74, 144, 226, 0.1); border-radius:12px; border-right: 3px solid #4A90E2;'>
            <span style='color:#4A90E2; font-weight:bold;'>\U0001F4AC You:</span><br>
            <span style='color:white;'>{text}</span>
        </div>
        """
        self.chat_display.append(user_html)
        self.get_ai_response(text)

    def on_error(self, msg):
        self.status_label.setText(msg)

    def reset_ui_state(self):
        self.voice_btn.setStyleSheet("""
            QPushButton { background: rgba(74, 144, 226, 0.2); border-radius: 18px; color: #4A90E2; font-size: 18px; min-width: 38px; min-height: 38px; }
            QPushButton:hover { background: rgba(74, 144, 226, 0.4); color: white; }
        """)

    # Mouse Drag
    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.drag_pos = event.globalPosition().toPoint()
    def mouseMoveEvent(self, event):
        if self.drag_pos:
            delta = event.globalPosition().toPoint() - self.drag_pos
            self.move(self.pos() + delta)
            self.drag_pos = event.globalPosition().toPoint()
    def mouseReleaseEvent(self, event): self.drag_pos = None

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
