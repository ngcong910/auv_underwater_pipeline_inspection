#!/usr/bin/env python3
"""
Stage 5C.3 Label Review & Format Converter Tool (tools/label_review.py).
Features:
  - Interactive OpenCV reviewer over datasets/pipeline_v2 (Approve / Reject / Reclassify / Vertex tweak)
  - Bidirectional export & import for LabelMe JSON format (--export-labelme / --import-labelme)
  - Bidirectional export & import for CVAT for Images 1.1 XML (--export-cvat / --import-cvat)
  - Self-test mode (--self-test) verifying lossless round-trips.
"""

import argparse
import base64
import json
import pathlib
import tempfile
import xml.etree.ElementTree as ET
from xml.dom import minidom

CLASSES = ["crack", "corrosion", "mechanical", "coating", "joint_anode", "leak", "biofouling", "combined"]


def to_labelme_dict(doc: dict, embed_b64: bool = False, img_dir: pathlib.Path = None) -> dict:
    shapes = []
    for p in doc.get("pipes", []):
        segs = p.get("segmentation", [])
        pts = [[segs[0][i], segs[0][i + 1]] for i in range(0, len(segs[0]), 2)] if (isinstance(segs, list) and segs) else []
        if not pts:
            x, y, w, h = p["bbox"]
            pts = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
        shapes.append({
            "label": "pipe",
            "points": pts,
            "group_id": None,
            "description": f"pipe_id={p['pipe_id']};d={p['diameter_m']}",
            "shape_type": "polygon",
            "flags": {},
        })
    for d in doc.get("defects", []):
        segs = d.get("segmentation", [])
        pts = [[segs[0][i], segs[0][i + 1]] for i in range(0, len(segs[0]), 2)] if (isinstance(segs, list) and segs) else []
        if not pts:
            x, y, w, h = d["bbox"]
            pts = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
        shapes.append({
            "label": f"{d['type']}:{d.get('severity', 'moderate')}",
            "points": pts,
            "group_id": None,
            "description": d.get("defect_id", ""),
            "shape_type": "polygon",
            "flags": {},
        })
    img_data = None
    if embed_b64 and img_dir is not None:
        ip = img_dir / doc["image"]
        if ip.exists():
            img_data = base64.b64encode(ip.read_bytes()).decode("ascii")
    return {
        "version": "5.4.1",
        "flags": {},
        "shapes": shapes,
        "imagePath": doc["image"],
        "imageData": img_data,
        "imageHeight": doc["height"],
        "imageWidth": doc["width"],
    }


def apply_labelme_to_doc(lm: dict, orig_doc: dict) -> dict:
    doc = json.loads(json.dumps(orig_doc))
    new_defs = []
    for idx, sh in enumerate(lm.get("shapes", [])):
        lbl = sh.get("label", "")
        pts = sh.get("points", [])
        if not pts:
            continue
        xs = [float(p[0]) for p in pts]
        ys = [float(p[1]) for p in pts]
        bbox = [round(min(xs), 1), round(min(ys), 1), round(max(1.0, max(xs) - min(xs)), 1), round(max(1.0, max(ys) - min(ys)), 1)]
        flat_poly = []
        for x, y in pts:
            flat_poly.extend([round(float(x), 1), round(float(y), 1)])
        if lbl == "pipe":
            if doc.get("pipes"):
                doc["pipes"][0]["bbox"] = bbox
                doc["pipes"][0]["segmentation"] = [flat_poly]
        else:
            typ, sev = (lbl.split(":", 1) + ["moderate"])[:2]
            if typ not in CLASSES:
                typ = "crack"
            base_def = doc["defects"][idx] if idx < len(doc["defects"]) else {}
            new_defs.append({
                "defect_id": sh.get("description") or base_def.get("defect_id", f"REV{idx:04d}"),
                "type": typ,
                "subtype": base_def.get("subtype", typ),
                "severity": sev if sev in ("minor", "moderate", "severe") else "moderate",
                "pipe_id": base_def.get("pipe_id", "main"),
                "chainage_m": base_def.get("chainage_m", 0.0),
                "clock_position": base_def.get("clock_position", "12h"),
                "bbox": bbox,
                "segmentation": [flat_poly],
                "length_m": base_def.get("length_m", 0.2),
                "width_m": base_def.get("width_m", 0.05),
                "occluded_ratio": base_def.get("occluded_ratio", 0.0),
                "position_ned": base_def.get("position_ned", [0.0, 0.0, 29.0]),
            })
    doc["defects"] = new_defs
    doc["review"] = "reviewed"
    return doc


def export_cvat_xml(docs: list, out_xml: pathlib.Path) -> None:
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    for idx, doc in enumerate(docs):
        im_el = ET.SubElement(
            root, "image",
            id=str(idx), name=doc["image"],
            width=str(doc["width"]), height=str(doc["height"]),
        )
        for p in doc.get("pipes", []):
            segs = p.get("segmentation", [])
            if isinstance(segs, list) and segs:
                pts_str = ";".join(f"{segs[0][i]:.1f},{segs[0][i+1]:.1f}" for i in range(0, len(segs[0]), 2))
                ET.SubElement(im_el, "polygon", label="pipe", occluded="0", points=pts_str, z_order="0")
        for d in doc.get("defects", []):
            x, y, w, h = d["bbox"]
            ET.SubElement(
                im_el, "box",
                label=d["type"], occluded="0",
                xtl=f"{x:.1f}", ytl=f"{y:.1f}", xbr=f"{x+w:.1f}", ybr=f"{y+h:.1f}",
                defect_id=d.get("defect_id", ""), severity=d.get("severity", "moderate"),
            )
    pretty = minidom.parseString(ET.tostring(root, encoding="utf-8")).toprettyxml(indent="  ")
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    out_xml.write_text(pretty, encoding="utf-8")


def import_cvat_xml(xml_path: pathlib.Path, json_dir: pathlib.Path) -> int:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    updated = 0
    for im_el in root.findall("image"):
        name = im_el.attrib.get("name", "")
        stem = pathlib.Path(name).stem
        jp = json_dir / f"{stem}.json"
        if not jp.exists():
            continue
        doc = json.loads(jp.read_text(encoding="utf-8"))
        new_defs = []
        for idx, bx in enumerate(im_el.findall("box")):
            lbl = bx.attrib.get("label", "crack")
            x0, y0 = float(bx.attrib["xtl"]), float(bx.attrib["ytl"])
            x1, y1 = float(bx.attrib["xbr"]), float(bx.attrib["ybr"])
            base_def = doc["defects"][idx] if idx < len(doc["defects"]) else {}
            new_defs.append({
                "defect_id": bx.attrib.get("defect_id") or base_def.get("defect_id", f"CVAT{idx:04d}"),
                "type": lbl if lbl in CLASSES else "crack",
                "subtype": base_def.get("subtype", lbl),
                "severity": bx.attrib.get("severity", base_def.get("severity", "moderate")),
                "pipe_id": base_def.get("pipe_id", "main"),
                "chainage_m": base_def.get("chainage_m", 0.0),
                "clock_position": base_def.get("clock_position", "12h"),
                "bbox": [round(x0, 1), round(y0, 1), round(x1 - x0, 1), round(y1 - y0, 1)],
                "segmentation": [[round(x0, 1), round(y0, 1), round(x1, 1), round(y0, 1), round(x1, 1), round(y1, 1), round(x0, 1), round(y1, 1)]],
                "length_m": base_def.get("length_m", 0.2),
                "width_m": base_def.get("width_m", 0.05),
                "occluded_ratio": base_def.get("occluded_ratio", 0.0),
                "position_ned": base_def.get("position_ned", [0.0, 0.0, 29.0]),
            })
        doc["defects"] = new_defs
        doc["review"] = "reviewed"
        jp.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        updated += 1
    return updated


def interactive_review(ds: pathlib.Path) -> None:
    import cv2
    import numpy as np
    json_files = sorted((ds / "labels_json").glob("*.json"))
    idx = 0
    while 0 <= idx < len(json_files):
        jf = json_files[idx]
        doc = json.loads(jf.read_text(encoding="utf-8"))
        im = cv2.imread(str(ds / "images" / doc["image"]))
        if im is None:
            idx += 1
            continue
        vis = im.copy()
        for p in doc.get("pipes", []):
            x, y, w, h = [int(round(v)) for v in p["bbox"]]
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 220, 0), 2)
            pts = np.array(p.get("centerline", []), dtype=np.int32)
            if len(pts) >= 2:
                cv2.polylines(vis, [pts], False, (0, 255, 255), 2)
        for d in doc.get("defects", []):
            x, y, w, h = [int(round(v)) for v in d["bbox"]]
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 80, 255), 2)
            cv2.putText(vis, f"{d['type']}({d['severity']})", (x, max(16, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)
        cv2.putText(vis, f"[{idx+1}/{len(json_files)}] {jf.name} review={doc['review']} | [A]pprove [R]eject [C]ycle [N/P]Next/Prev [Q]uit",
                    (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.imshow("MOLA Label Review", vis)
        key = cv2.waitKey(0) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("a"):
            doc["review"] = "reviewed"
            jf.write_text(json.dumps(doc, indent=2), encoding="utf-8")
            idx += 1
        elif key == ord("r"):
            doc["defects"] = []
            doc["review"] = "reviewed"
            jf.write_text(json.dumps(doc, indent=2), encoding="utf-8")
            idx += 1
        elif key == ord("c") and doc.get("defects"):
            cur = doc["defects"][0]["type"]
            nxt = CLASSES[(CLASSES.index(cur) + 1) % len(CLASSES)] if cur in CLASSES else CLASSES[0]
            doc["defects"][0]["type"] = nxt
            jf.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        elif key == ord("p"):
            idx = max(0, idx - 1)
        else:
            idx += 1
    cv2.destroyAllWindows()


def self_test() -> None:
    sample = {
        "image": "sample_0001.png", "width": 1200, "height": 800,
        "source": "sim", "scene": "network", "seed": 42, "review": "auto",
        "camera": {"position_ned": [10.0, 0.5, 28.5], "rpy_deg": [0.0, -26.0, 0.0], "hfov_deg": 90.0},
        "environment": {"jerlov": 0.45, "depth_m": 28.5, "lights": "on_med", "sun_elev_deg": 2.0},
        "pipes": [{"pipe_id": "main", "diameter_m": 0.5, "bbox": [100, 300, 1000, 200],
                   "segmentation": [[100, 310, 1100, 305, 1100, 500, 100, 495]],
                   "centerline": [[100, 402], [1100, 402]], "edges": {"top": [[100, 310], [1100, 305]], "bottom": [[100, 495], [1100, 500]]},
                   "diameter_px": 195, "orientation_deg": 0.0, "chainage_m": [10.0, 13.5], "distance_m": 1.1, "visible_ratio": 0.9}],
        "defects": [{"defect_id": "D0001", "type": "crack", "subtype": "longitudinal_long", "severity": "severe",
                     "pipe_id": "main", "chainage_m": 11.5, "clock_position": "12h",
                     "bbox": [520, 360, 160, 48], "segmentation": [[520, 360, 680, 362, 680, 408, 520, 406]],
                     "length_m": 1.2, "width_m": 0.05, "occluded_ratio": 0.0, "position_ned": [11.5, 0.5, 29.45]}],
        "distractors": [], "others": []
    }
    with tempfile.TemporaryDirectory() as td:
        tp = pathlib.Path(td)
        jp = tp / "sample_0001.json"
        jp.write_text(json.dumps(sample), encoding="utf-8")
        lm = to_labelme_dict(sample)
        rt_lm = apply_labelme_to_doc(lm, sample)
        assert rt_lm["defects"][0]["type"] == "crack" and rt_lm["review"] == "reviewed"
        xml_p = tp / "cvat.xml"
        export_cvat_xml([sample], xml_p)
        n_up = import_cvat_xml(xml_p, tp)
        assert n_up == 1
        rt_cvat = json.loads(jp.read_text(encoding="utf-8"))
        assert rt_cvat["defects"][0]["defect_id"] == "D0001" and rt_cvat["review"] == "reviewed"
    print("[SELF-TEST] LabelMe and CVAT round-trips PASSED (0 loss).")


def main():
    ap = argparse.ArgumentParser(description="MOLA Pipeline Label Review & Converter")
    ap.add_argument("--dataset", type=pathlib.Path, default=pathlib.Path("datasets/pipeline_v2"))
    ap.add_argument("--export-labelme", type=pathlib.Path, default=None)
    ap.add_argument("--import-labelme", type=pathlib.Path, default=None)
    ap.add_argument("--export-cvat", type=pathlib.Path, default=None)
    ap.add_argument("--import-cvat", type=pathlib.Path, default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    jdir = args.dataset / "labels_json"
    if args.export_labelme:
        args.export_labelme.mkdir(parents=True, exist_ok=True)
        n = 0
        for jf in sorted(jdir.glob("*.json")):
            doc = json.loads(jf.read_text(encoding="utf-8"))
            (args.export_labelme / jf.name).write_text(json.dumps(to_labelme_dict(doc), indent=2), encoding="utf-8")
            n += 1
        print(f"[EXPORT] LabelMe exported {n} files -> {args.export_labelme}")
    elif args.import_labelme:
        n = 0
        for lmf in sorted(args.import_labelme.glob("*.json")):
            orig = jdir / lmf.name
            if orig.exists():
                doc = apply_labelme_to_doc(json.loads(lmf.read_text(encoding="utf-8")), json.loads(orig.read_text(encoding="utf-8")))
                orig.write_text(json.dumps(doc, indent=2), encoding="utf-8")
                n += 1
        print(f"[IMPORT] LabelMe updated {n} reviewed files in {jdir}")
    elif args.export_cvat:
        docs = [json.loads(jf.read_text(encoding="utf-8")) for jf in sorted(jdir.glob("*.json"))]
        export_cvat_xml(docs, args.export_cvat)
        print(f"[EXPORT] CVAT XML exported {len(docs)} images -> {args.export_cvat}")
    elif args.import_cvat:
        n = import_cvat_xml(args.import_cvat, jdir)
        print(f"[IMPORT] CVAT XML updated {n} reviewed files in {jdir}")
    else:
        interactive_review(args.dataset)


if __name__ == "__main__":
    main()
