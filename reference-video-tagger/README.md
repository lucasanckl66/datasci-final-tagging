# Reference Video Tagger

Add your own tags with example images, analyze a video, and review frames the app labels **Unclear**. The app runs locally in a browser and exports timestamped results as a CSV.

## Run in VS Code

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS or Linux, use the corresponding virtual environment commands.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Streamlit opens the app in your browser. The first analysis downloads the pretrained MobileNetV3 Small weights. Video and example processing runs locally on the CPU.

## Use the app

1. In **Example images**, type a tag such as `Bicycle`, select one or more JPEG, PNG, or WebP images, and click **Save examples**. Use several photos with different viewpoints or lighting when you have them. Enter the same tag name to add more examples.
2. In **Tag video**, upload a video and click **Analyze video**. An H.264 MP4 is a good choice for browser playback. The default interval samples about one frame per second across the clip.
3. In **Review**, select an **Unclear** frame and inspect its thumbnail. Choose or type a tag, click **No matching tag**, or leave it pending. Switch to **All frames** to review any model match or revise a decision.
4. Click **Download CSV**. The CSV includes the original model result, any human decision, and a `needs_human_review` field. Download it before starting another analysis or closing the browser. Saved example images are kept in `.tagger-data/examples.sqlite3`.

## How matching works

The app uses a pretrained image model to compare each sampled frame with your examples. It assigns at most one tag per sampled frame. For best results, use examples with framing similar to the video and a clearly visible subject. Small objects and brief appearances are easier to miss.

**Unclear** means the best example match fell below the similarity threshold or two tags scored too closely. The scores measure visual similarity. The defaults are adjustable in **Matching settings** so you can evaluate them on your own clips.


Open: 
cd "$env:USERPROFILE\Documents\GitHub\datasci-final-tagging\reference-video-tagger"
.\.venv\Scripts\python.exe -m streamlit run app.py

Streamlit link: https://lucasantagging.streamlit.app/

# TwelveLabs

Prompt used: Based only on the visible Squad gameplay, classify the main subject of this clip. Return exactly one label: Tank, IFV/APC, Infantry, Light vehicle, or Unclear. Use Unclear if you can’t confidently identify the main subject.
https://playground.twelvelabs.io/analyze

# Results 

Results for the videos used

## Vibe-coded tagging software
Minimum similarity used: 0.70
Minimum lead used: 0.08
Seconds between samples: 0.40
- ifv.mp4: Tentative tag · Tank · 58.7% weighted agreement
- ifv1.mp4: Tentative tag · light vehicle · 56.8% weighted agreement, Runner-up · IFV/APC (0.018 behind)
- ifv2.mp4: Overall tag · Tank · 83.9% weighted agreement
- inf.mp4: Tentative tag · IFV/APC · 44.7% weighted agreement, Runner-up · Infantry (0.040 behind)
- inf1.mp4: Tentative tag · Tank · 62.1% weighted agreement
- inf2.mp4: Tentative tag · Tank · 51.5% weighted agreement
- lightvic.mp4: Tentative tag · Tank · 48.4% weighted agreement
- lightvic1.mp4: Tentative tag · Tank · 75.8% weighted agreement, Runner-up · light vehicle (0.018 behind)
- lightvic2.mp4: Overall tag · light vehicle · 93.2% weighted agreement
- lightvic3.mp4: Tentative tag · light vehicle · 71.7% weighted agreement
- lightvic4.mp4: Closest tag · Tank (0.697 similarity), Runner-up · light vehicle (0.045 behind)
- lightvic5.mp4: Tentative tag · light vehicle · 44.3% weighted agreement
- tank.mp4: Overall tag · Tank · 81.3% weighted agreement
- tank1.mp4: Overall tag · light vehicle · 81.5% weighted agreement