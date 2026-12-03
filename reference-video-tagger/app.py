import csv
from collections import Counter, defaultdict
from io import StringIO
from pathlib import Path

import av
import streamlit as st

from tagger import UNCLEAR, ExampleStore, ImageEncoder, analyze_video, reference_bank


EXAMPLES_PATH = Path(__file__).resolve().parent / ".tagger-data" / "examples.sqlite3"


@st.cache_resource
def load_encoder():
    return ImageEncoder()


def manage_examples(store, groups):
    if message := st.session_state.pop("example_message", None):
        st.success(message)

    revision = st.session_state.get("examples_revision", 0)
    with st.form(f"examples_{revision}"):
        tag = st.text_input("Tag name", placeholder="Bicycle", max_chars=80)
        files = st.file_uploader(
            "Example images", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True
        )
        st.caption("Use several images where the subject is prominent. Enter an existing tag name to add more examples.")
        if st.form_submit_button("Save examples", type="primary"):
            try:
                saved = store.save(tag, [(file.name, file.getvalue()) for file in files])
            except ValueError as error:
                st.error(str(error))
            else:
                if saved:
                    st.session_state.example_message = f"Saved {saved} example {'image' if saved == 1 else 'images'}."
                    st.session_state.examples_revision = revision + 1
                    st.rerun()
                st.info("These images are already saved for this tag.")

    if not groups:
        return

    st.subheader("Saved tags")
    tag_name = st.selectbox("Browse tags", list(groups))
    examples = {example.id: example for example in groups[tag_name]}
    left, right = st.columns([1, 2])
    with left:
        selected = st.selectbox(
            "Browse examples",
            list(examples),
            format_func=lambda example_id: f"{examples[example_id].filename} (#{example_id})",
        )
        st.caption(f"{len(examples)} {'example' if len(examples) == 1 else 'examples'} saved for {tag_name}")
        if st.button("Remove selected example"):
            store.remove(selected)
            st.rerun()
    with right:
        st.image(examples[selected].jpeg, width=300)


def tag_video(examples):
    left, right = st.columns([3, 2], gap="large")
    with left:
        uploaded = st.file_uploader("Video file", type=["mp4", "mov", "webm"], key="video_file")
        if uploaded is not None:
            st.video(uploaded.getvalue(), format={".mov": "video/quicktime", ".webm": "video/webm"}.get(
                Path(uploaded.name).suffix.lower(), "video/mp4"
            ))
    with right:
        interval = st.number_input("Seconds between samples", min_value=0.25, max_value=30.0, value=1.0, step=0.25)
        with st.expander("Matching settings"):
            minimum_similarity = st.slider("Minimum similarity", 0.0, 1.0, 0.70, 0.01)
            minimum_margin = st.slider("Minimum lead over the next tag", 0.01, 0.50, 0.08, 0.01)
            st.caption("A frame goes to human review if its best match is too weak or the top two tags are too close.")

        if not examples:
            st.info("Save at least one tag with example images to start.")
        if not st.button("Analyze video", type="primary", disabled=not examples or uploaded is None):
            return

        with st.status("Preparing the image model…", expanded=True) as status:
            try:
                st.write("The first analysis downloads the model weights.")
                encoder = load_encoder()
                bank = reference_bank(examples, encoder)
                counter = st.empty()
                status.update(label="Analyzing sampled frames…")
                predictions = analyze_video(
                    uploaded.getvalue(), interval, bank, encoder, minimum_similarity, minimum_margin,
                    update=lambda count: counter.write(f"Analyzed {count} frames."),
                )
            except (av.error.FFmpegError, OSError, RuntimeError, ValueError) as error:
                st.error(str(error))
                status.update(label="Could not analyze the video", state="error")
                return

            st.session_state.analysis = {
                "id": st.session_state.get("analysis", {}).get("id", 0) + 1,
                "name": uploaded.name,
                "predictions": predictions,
                "labels": list(bank),
                "reviews": {},
                "interval": interval,
                "minimum_similarity": minimum_similarity,
                "minimum_margin": minimum_margin,
            }
            pending = sum(item.tag == UNCLEAR for item in predictions)
            status.update(label=f"Analysis complete · {len(predictions)} frames · {pending} need review", state="complete")
            st.write("Open the Review tab to see the results.")


def results_rows(run):
    rows = []
    reviews = run["reviews"]
    for index, item in enumerate(run["predictions"]):
        pending = item.tag == UNCLEAR and index not in reviews
        if index in reviews:
            status = "Reviewed" if reviews[index] else "Reviewed – no matching tag"
            final_tag = reviews[index]
        else:
            status = "Needs human review" if pending else "Model match"
            final_tag = item.tag
        rows.append({
            "video": run["name"],
            "timestamp_seconds": item.timestamp,
            "tag": final_tag,
            "status": status,
            "needs_human_review": pending,
            "model_tag": item.tag,
            "closest_tag": item.closest_tag,
            "similarity": round(item.similarity, 4),
            "runner_up": item.runner_up,
            "margin": "" if item.margin is None else round(item.margin, 4),
            "review_reason": item.reason,
            "sample_interval_seconds": run["interval"],
            "minimum_similarity": run["minimum_similarity"],
            "minimum_margin": run["minimum_margin"],
        })
    return rows


def make_csv(rows):
    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("utf-8-sig")


def show_clip_summary(rows):
    support = Counter()
    weighted_support = Counter()
    accepted = Counter()
    labels = {}
    base_weight = max(1, len(rows) - 1)
    total_weight = 0
    for index, row in enumerate(rows):
        # Weights grow from 1x to 2x in sample order, using integer votes.
        weight = base_weight + index
        total_weight += weight
        tentative = row["needs_human_review"]
        label = row["closest_tag"] if tentative else row["tag"]
        if not label:
            continue
        key = label.casefold()
        labels.setdefault(key, label)
        support[key] += 1
        weighted_support[key] += weight
        if not tentative:
            accepted[key] += 1

    if not support:
        st.info("Overall tag · No matching tag")
        return

    leaders = weighted_support.most_common(2)
    tag, weighted_votes = leaders[0]
    if len(leaders) == 2 and weighted_votes == leaders[1][1]:
        st.warning("Overall tag · Unclear. Multiple tags tied in the weighted vote.")
        return

    votes = support[tag]
    with st.container(border=True):
        st.metric("Most likely tag", labels[tag])
        st.caption(
            f"Counted for {votes} of {len(rows)} sampled frames · {weighted_votes / total_weight:.1%} of weighted votes. "
            "Later samples count up to twice as much as the first."
        )
        if votes * 2 > len(rows) and weighted_votes * 2 > total_weight:
            st.success(f"Overall tag · {labels[tag]} · Confident by frame vote")
        else:
            st.warning("Overall tag · Unclear. The leading tag needs a majority of frames and weighted votes.")
        st.caption(f"Frames that passed the matching checks or were confirmed in Review for this tag · {accepted[tag]}")


def review_results(run):
    if run is None:
        st.info("Analyze a video to see timestamped tags and the review queue.")
        return

    rows = results_rows(run)
    pending = [index for index, row in enumerate(rows) if row["needs_human_review"]]
    st.subheader(run["name"])
    show_clip_summary(rows)
    metrics = st.columns(3)
    metrics[0].metric("Sampled frames", len(rows))
    metrics[1].metric("Needs human review", len(pending))
    metrics[2].metric("Reviewed", len(run["reviews"]))
    if pending:
        st.warning("Review the frames marked Unclear and choose a tag or mark them as having no matching tag.")

    scope = st.radio("Frames to show", ["Needs review", "All frames"], horizontal=True, key=f"scope_{run['id']}")
    options = pending if scope == "Needs review" else list(range(len(rows)))
    if options:
        selected = st.selectbox(
            "Select a frame",
            options,
            format_func=lambda index: f"{rows[index]['timestamp_seconds']:.3f}s · {rows[index]['tag'] or 'No matching tag'}",
            key=f"frame_{run['id']}_{scope}_{len(options)}",
        )
        item = run["predictions"][selected]
        left, right = st.columns([3, 2], gap="large")
        with left:
            st.image(item.thumbnail, width="stretch")
        with right:
            st.write(f"**Model result** · {item.tag}")
            st.write(f"**Closest tag** · {item.closest_tag} ({item.similarity:.3f} similarity)")
            if item.runner_up:
                st.write(f"**Runner-up** · {item.runner_up} ({item.margin:.3f} behind)")
            if item.reason:
                st.caption(item.reason)
            if selected in run["reviews"]:
                st.success(f"Human review · {run['reviews'][selected] or 'No matching tag'}")

            choice = st.selectbox(
                "Tag for this frame",
                run["labels"],
                index=None,
                placeholder="Choose a tag or type a new one",
                accept_new_options=True,
                key=f"decision_{run['id']}_{selected}",
            )
            buttons = st.columns(2)
            if buttons[0].button("Save tag", type="primary", disabled=not (choice or "").strip()):
                cleaned = choice.strip()
                if cleaned.casefold() == UNCLEAR.casefold():
                    st.error("Choose a tag other than 'Unclear'.")
                else:
                    run["reviews"][selected] = cleaned
                    st.rerun()
            if buttons[1].button("No matching tag"):
                run["reviews"][selected] = ""
                st.rerun()
            if selected in run["reviews"] and st.button("Undo review"):
                del run["reviews"][selected]
                st.rerun()
    else:
        st.success("No frames are waiting for human review.")

    st.dataframe(
        [{"Time (s)": row["timestamp_seconds"], "Tag": row["tag"] or "—", "Status": row["status"],
          "Closest tag": row["closest_tag"], "Similarity": row["similarity"]} for row in rows],
        hide_index=True,
        width="stretch",
    )
    st.download_button(
        "Download CSV", make_csv(rows), f"{Path(run['name']).stem}_tags.csv", "text/csv", on_click="ignore"
    )


def main():
    st.set_page_config(page_title="Reference Video Tagger", layout="wide")
    st.title("Reference Video Tagger")
    st.caption("Create tags from example images and review uncertain matches from video.")
    store = ExampleStore(EXAMPLES_PATH)
    examples = store.list_examples()
    groups = defaultdict(list)
    for example in examples:
        groups[example.tag].append(example)

    examples_tab, video_tab, review_tab = st.tabs(["Example images", "Tag video", "Review"])
    with examples_tab:
        manage_examples(store, groups)
    with video_tab:
        tag_video(examples)
    with review_tab:
        review_results(st.session_state.get("analysis"))


if __name__ == "__main__":
    main()
