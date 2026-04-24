# gui.py

import os
import subprocess
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk

# GUI
def browse_image():
    file_path = filedialog.askopenfilename()
    if not file_path:
        return
        
    try:
        # Call main.py to handle prediction avoiding DLL issues in this process
        result_text.set("Predicting...")
        root.update()
        
        cmd = ["python", "main.py", "--predict", file_path]
        
        # Run subprocess
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode != 0:
             raise Exception(result.stderr)
             
        output = result.stdout
        
        # Parse output
        label = "Unknown"
        confidence = "0.0"
        overlay_path = None
        
        for line in output.splitlines():
             if line.startswith("LABEL:"):
                 label = line.split(":", 1)[1]
             elif line.startswith("CONFIDENCE:"):
                 confidence = line.split(":", 1)[1]
             elif line.startswith("OVERLAY:"):
                 path = line.split(":", 1)[1]
                 if path != "NONE":
                     overlay_path = path

        # Display Result
        if overlay_path and os.path.exists(overlay_path):
             display_img = Image.open(overlay_path).convert('RGB')
        else:
             display_img = Image.open(file_path).convert('RGB')
             
        display_img = display_img.resize((250, 250))
        img_tk = ImageTk.PhotoImage(display_img)
        panel.config(image=img_tk)
        panel.image = img_tk
        
        result_text.set(f"Prediction: {label}\nConfidence: {confidence}%")

    except Exception as e:
        messagebox.showerror("Prediction Error", f"Failed to predict: {e}")
        result_text.set("Error occurred")

# Main Window
root = tk.Tk()
root.title("Oral Cancer Detection")
root.geometry("400x450")

# GUI Components
btn = tk.Button(root, text="Select Image", command=browse_image)
btn.pack(pady=10)

panel = tk.Label(root)
panel.pack()

result_text = tk.StringVar()
result_label = tk.Label(root, textvariable=result_text, font=("Arial", 14))
result_label.pack(pady=20)

root.mainloop()
