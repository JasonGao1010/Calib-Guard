#!/usr/bin/env python3
"""Lightweight CyberPPT validator for generated PPTX packages.

This is a repository-local structural checker used by the CyberPPT workflow.
It intentionally avoids python-pptx for generation; it only inspects ZIP/XML
and accompanying manifest / visual QA JSON files.
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET


NS = {
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
}


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def inspect_pptx(path):
    result = {"slide_count": 0, "slides": []}
    with zipfile.ZipFile(path) as z:
        slide_names = sorted(
            n for n in z.namelist()
            if n.startswith("ppt/slides/slide") and n.endswith(".xml")
        )
        result["slide_count"] = len(slide_names)
        for name in slide_names:
            xml = z.read(name)
            root = ET.fromstring(xml)
            pics = root.findall(".//p:pic", NS)
            shapes = root.findall(".//p:sp", NS)
            texts = [t.text for t in root.findall(".//a:t", NS) if t.text]
            result["slides"].append({
                "name": name,
                "pictures": len(pics),
                "shapes": len(shapes),
                "text_count": len(texts),
                "texts": texts,
            })
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pptx")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--visual-qa", required=True)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--json-out")
    args = ap.parse_args()

    errors = []
    warnings = []
    pptx_path = Path(args.pptx)
    if not pptx_path.exists():
        errors.append({"code": "PPTX_MISSING", "message": str(pptx_path)})
        report = {"errors": errors, "warnings": warnings}
        print(json.dumps(report, ensure_ascii=False, indent=2))
        sys.exit(1)

    try:
        info = inspect_pptx(pptx_path)
    except Exception as exc:
        errors.append({"code": "PPTX_XML_INSPECT_FAILED", "message": str(exc)})
        info = {"slide_count": 0, "slides": []}

    manifest = load_json(args.manifest)
    visual_qa = load_json(args.visual_qa)
    mslides = manifest.get("slides", [])
    qslides = visual_qa.get("slides", [])

    if len(mslides) != info["slide_count"]:
        errors.append({"code": "MANIFEST_SLIDE_COUNT_MISMATCH", "message": f"manifest={len(mslides)} pptx={info['slide_count']}"})
    if len(qslides) != info["slide_count"]:
        errors.append({"code": "VISUAL_QA_SLIDE_COUNT_MISMATCH", "message": f"visual_qa={len(qslides)} pptx={info['slide_count']}"})

    forbidden_meta = ["target_language", "effective_language", "language=Chinese", "目标语言=中文"]
    for idx, slide_info in enumerate(info["slides"], start=1):
        manifest_slide = next((s for s in mslides if s.get("slide") == idx), None)
        qa_slide = next((s for s in qslides if s.get("slide") == idx), None)
        if manifest_slide is None:
            errors.append({"code": "MANIFEST_SLIDE_MISSING", "slide": idx})
            continue
        if qa_slide is None:
            errors.append({"code": "VISUAL_QA_SLIDE_MISSING", "slide": idx})
            continue
        expected_pictures = manifest_slide.get("expected_pictures")
        if expected_pictures == 0 and slide_info["pictures"] != 0:
            errors.append({"code": "PICTURES_NOT_ALLOWED", "slide": idx, "pictures": slide_info["pictures"]})
        qe = manifest_slide.get("qa_expectations", {})
        for key in ["all_key_text_editable", "dual_gate_required", "visual_semantics_required"]:
            if qe.get(key) is not True:
                errors.append({"code": "MANIFEST_DUAL_GATE_INCOMPLETE", "slide": idx, "field": key})
        if manifest_slide.get("generation_engine", {}).get("tool") not in ["pptxgenjs", "pptx-generator"]:
            errors.append({"code": "INVALID_GENERATION_ENGINE", "slide": idx})
        if qa_slide.get("deliverable_allowed") is not True:
            errors.append({"code": "VISUAL_QA_NOT_DELIVERABLE", "slide": idx})
        for field in ["blueprint_render_path", "ppt_render_path", "side_by_side_comparison_path", "visual_differences"]:
            if field not in qa_slide:
                errors.append({"code": "VISUAL_QA_FIELD_MISSING", "slide": idx, "field": field})
        for txt in slide_info["texts"]:
            if any(tok in txt for tok in forbidden_meta):
                errors.append({"code": "LANGUAGE_METADATA_VISIBLE", "slide": idx, "text": txt})
        if slide_info["text_count"] < 3:
            warnings.append({"code": "LOW_TEXT_COUNT", "slide": idx, "text_count": slide_info["text_count"]})

    report = {
        "pptx": str(pptx_path),
        "strict": bool(args.strict),
        "info": info,
        "errors": errors,
        "warnings": warnings,
    }
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
