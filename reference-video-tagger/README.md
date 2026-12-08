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
Minimum lead used: 0.04
Seconds between samples: 0.25
- ifv.mp4: Overall tag · Tank · 100.0% weighted agreement
- ifv1.mp4: Tentative tag · Tank · 75.6% weighted agreement
- ifv2.mp4: Overall tag · Unclear. 0 of 26 sampled frames qualified to vote, Closest tag · IFV/APC (0.590 similarity)
- ifv3.mp4: Overall tag · Unclear. 0 of 32 sampled frames qualified to vote, Closest tag · IFV/APC (0.373 similarity)
- inf.mp4: Overall tag · light vehicle · 100.0% weighted agreement, Runner-up · Infantry (0.040 behind)
- inf1.mp4: Overall tag · Unclear. 0 of 4 sampled frames qualified to vote, Closest tag · Infantry (0.589 similarity)
- inf2.mp4: Overall tag · IFV/APC · 100.0% weighted agreement
- inf3.mp4: Overall tag · Unclear. 0 of 8 sampled frames qualified to vote, Closest tag · Tank (0.609 similarity)
- inf4.mp4: Overall tag · Unclear. 0 of 17 sampled frames qualified to vote, Closest tag · Infantry (0.685 similarity)
- inf5.mp4: Overall tag · Unclear. 0 of 11 sampled frames qualified to vote, Closest tag · Infantry (0.648 similarity)
- lightvic.mp4: Overall tag · Unclear. 0 of 29 sampled frames qualified to vote, Closest tag · Tank (0.638 similarity)
- lightvic2.mp4: Overall tag · light vehicle · 100.0% weighted agreement
- lightvic3.mp4: Overall tag · light vehicle · 100.0% weighted agreement
- lightvic4.mp4: Overall tag · Unclear. 0 of 31 sampled frames qualified to vote, Closest tag · Tank (0.697 similarity), Runner-up · light vehicle (0.045 behind)
- lightvic5.mp4: Overall tag · Unclear. 0 of 46 sampled frames qualified to vote, Closest tag · IFV/APC (0.532 similarity)
- tank.mp4: Overall tag · Tank · 100.0% weighted agreement
- tank1.mp4: Overall tag · Unclear. 0 of 51 sampled frames qualified to vote, Closest tag · Tank (0.617 similarity)
- tank2.mp4: Overall tag · Unclear. 0 of 27 sampled frames qualified to vote, Closest tag · light vehicle (0.555 similarity)
- tank3.mp4: Overall tag · Unclear. 0 of 11 sampled frames qualified to vote, Closest tag · IFV/APC (0.530 similarity)
- tank4.mp4: Overall tag · Unclear. 0 of 40 sampled frames qualified to vote, Closest tag · light vehicle (0.556 similarity)
- tank5.mp4: Overall tag · Unclear. 0 of 68 sampled frames qualified to vote, Closest tag · Tank (0.517 similarity)

## TwelveLabs (Pegasus 1.6)
- ifv.mp4: IFV/APC
- ifv1.mp4: IFV/APC 
- ifv2.mp4: Tank
- ifv3.mp4: IFV/APC
- inf.mp4: Tank
- inf1.mp4: Unclear
- inf2.mp4: Infantry
- inf3.mp4: Tank
- inf4.mp4: Tank
- inf5.mp4: Infantry
- lightvic.mp4: Light vehicle
- lightvic2.mp4: IFV/APC
- lightvic3.mp4: Light vehicle or IFV/APC
- lightvic4.mp4: Light vehicle
- lightvic5.mp4: IFV/APC
- tank.mp4: Tank
- tank1.mp4: Tank
- tank2.mp4: Tank
- tank3.mp4: Tank
- tank4.mp4: Tank
- tank5.mp4: Tank