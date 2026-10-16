"""Command line: build-cv, run, eval, preview and frame (see ``nssim <command> -h``)."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
from pathlib import Path

from nssim import paths
from nssim.paths import REPO_ROOT


def _cv_dir(arg: str | None) -> Path:
    path = paths.cv_dir(arg)
    if not (path / "src").is_dir():
        sys.exit(paths.missing_hint(path, "Northstar-CV", "NORTHSTAR_CV_DIR"))
    return path


def _config(args):
    from nssim.scenarios import SCENARIOS

    if args.scenario not in SCENARIOS:
        sys.exit(f"unknown scenario {args.scenario!r}; choose from {', '.join(SCENARIOS)}")
    cfg = SCENARIOS[args.scenario]()
    if getattr(args, "duration", None):
        cfg.duration_s = args.duration
    if getattr(args, "turret", None):
        cfg.turret.mode = args.turret
    if getattr(args, "fps", None):
        cfg.fps = args.fps
    return _apply_common(cfg, args)


def _apply_common(cfg, args):
    """run / drive options that change the scenario itself."""
    if getattr(args, "no_compress", False):
        cfg.compress_frames = False
    if getattr(args, "terrain", None):
        cfg.terrain = args.terrain
    if getattr(args, "camera", None):
        from nssim.camera import CameraModel

        offset = cfg.initial_aim_offset_deg
        scale = None
        if offset != [0.0, 0.0]:  # offsets made as fractions of the default camera's field of view
            scale = (offset[0] / cfg.camera.hfov_deg, offset[1] / cfg.camera.vfov_deg)
        cfg.camera = CameraModel() if args.camera == "ideal" else CameraModel.from_cameramodel(args.camera)
        if scale is not None:
            cfg.initial_aim_offset_deg = [scale[0] * cfg.camera.hfov_deg, scale[1] * cfg.camera.vfov_deg]
    if getattr(args, "sensor_noise", None):
        read, _, shot = args.sensor_noise.partition(",")
        cfg.optics.read_noise_dn = float(read)
        cfg.optics.shot_noise_gain = float(shot) if shot else 0.1
    for target in cfg.targets:
        if getattr(args, "plate_height", None) is not None:
            target.spec.z_offset = args.plate_height
        if getattr(args, "radius", None) is not None:
            target.spec.radius_high = target.spec.radius_low = args.radius
        if getattr(args, "radius_low", None) is not None:
            target.spec.radius_low = args.radius_low
        if getattr(args, "omega", None) is not None and hasattr(target.motion, "omega"):
            target.motion.omega = args.omega
        if getattr(args, "spin0", None) is not None and hasattr(target.motion, "spin0"):
            target.motion.spin0 += math.radians(args.spin0)
    return cfg


def _runner(cfg, cv_dir: Path, out_dir: Path):
    from nssim.runner import Runner
    from nssim.sim.assets import TrAssets
    from nssim.sim.robot_constants import load_plate_dims, load_robot_constants

    assets = TrAssets(plate_dims=load_plate_dims(cv_dir))
    return Runner(cfg, load_robot_constants(cv_dir), out_dir, assets)


def cmd_build_cv(args) -> None:
    from nssim.cv_build import build

    binary = build(_cv_dir(args.cv_dir), jetpack=args.jetpack, cuda_arch=args.cuda_arch, rebuild_images=args.rebuild_images)
    print(f"[nssim] built {binary}")


def cmd_run(args) -> None:
    _execute(_config(args), args, live="view" if args.view else None)


def cmd_drive(args) -> None:
    from nssim.scenarios import drive

    cfg = drive(distance=args.distance, enemies=args.enemies, **({"fps": args.fps} if args.fps else {}))
    if args.turret:
        cfg.turret.mode = args.turret
    _execute(_apply_common(cfg, args), args, live="drive", speed=args.speed, max_spin=args.max_spin)


def _execute(cfg, args, live: str | None, **live_options) -> None:
    """Start Northstar-CV, run the scenario (optionally in the live viewer), evaluate."""
    from nssim.eval import evaluate, format_summary

    cv_dir = _cv_dir(args.cv_dir)
    launcher = None if args.no_launch else _launcher(args, cv_dir)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out) if args.out else REPO_ROOT / "runs" / f"{stamp}_{cfg.name}"
    try:
        runner = _runner(cfg, cv_dir, out_dir)
    except OSError as e:
        if e.errno in (98, 10048):  # address in use (Linux, Windows)
            sys.exit(f"ports {cfg.frame_port}/{cfg.uart_port}/{cfg.telemetry_port} are in use: is another nssim run "
                     "or drive still going? Only one can run at a time.")
        raise
    session = None
    if live:
        from nssim.live import LiveSession

        session = LiveSession(runner, drive=live == "drive", show_cv=not args.no_cv_window, **live_options)
    dashboard = _start_dashboard(args.dashboard_port, runner) if args.dashboard else None

    if launcher is not None:
        print("[nssim] starting Northstar-CV:", " ".join(launcher.command()), flush=True)
        launcher.start(out_dir / "cv.log")
    try:
        runner.run(session)
    except KeyboardInterrupt:
        print("[nssim] interrupted", flush=True)
    finally:
        if session is not None:
            session.close()
        if launcher is not None:
            launcher.stop()
        if dashboard is not None:
            dashboard.stop()
    summary = evaluate(out_dir)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(format_summary(summary))
    print(f"[nssim] run saved to {out_dir} (full metrics in summary.json)")


def _start_dashboard(port: int, runner):
    from nssim.dashboard import DashboardServer

    server = _serve(DashboardServer(port=port), "--dashboard-port")
    runner.bus.subscribe(server)
    return server


def _serve(server, port_option: str):
    """Start a dashboard server and say where to find it."""
    from nssim.cv_launcher import local_address_towards

    try:
        server.start()
    except OSError as e:
        sys.exit(f"can't serve the dashboard on port {server.port} ({e.strerror}); pick another with {port_option}")
    urls = [f"http://localhost:{server.port}"]
    try:
        urls.append(f"http://{local_address_towards('8.8.8.8')}:{server.port}  (other devices on your network)")
    except OSError:
        pass  # no network: this machine only
    print("[nssim] dashboard: " + "\n                   ".join(urls), flush=True)
    return server


def cmd_dashboard(args) -> None:
    """Serve a recorded run in the dashboard until Ctrl+C."""
    import time

    from nssim.dashboard import DashboardServer
    from nssim.dashboard.replay import run_events
    from nssim.sim.robot_constants import load_robot_constants

    run_dir = Path(args.run_dir)
    if not (run_dir / "frames.jsonl").is_file():
        sys.exit(f"{run_dir} doesn't look like a run (no frames.jsonl)")
    try:
        yaw_offset = load_robot_constants(paths.cv_dir(args.cv_dir)).yaw_offset
    except (OSError, ValueError):
        yaw_offset = (0.0, 0.0, 0.0)  # only moves the robots' bearing a little
    print(f"[nssim] loading {run_dir}", flush=True)
    server = DashboardServer(port=args.port)
    server.load(run_events(run_dir, yaw_offset))
    _serve(server, "--port")
    print("[nssim] serving until Ctrl+C", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


def _launcher(args, cv_dir: Path):
    """Where Northstar-CV runs: over SSH on the Jetson, or in Docker here."""
    from nssim.cv_launcher import CvContainer, CvRemote

    if args.jetson:
        build_dir = args.jetson_build
        if build_dir is None:
            # Where scripts/dev.sh builds: JetPack 6's container has build/jetpack6 as its build/.
            build_dir = "build/jetpack6" if args.jetson_image and args.jetson_image.endswith(":jetpack6") else "build"
        remote = CvRemote(host=args.jetson, cv_dir=args.jetson_dir, build_dir=build_dir,
                          harness_host=args.harness_ip, image=args.jetson_image)
        where = f"in {args.jetson_image} " if args.jetson_image else ""
        print(f"[nssim] Northstar-CV ({args.jetson_dir}/{build_dir}) runs {where}on {args.jetson} and connects "
              f"back to {remote.harness_host}", flush=True)
        return remote

    from nssim.cv_build import TOOLCHAINS, binary_path, image_exists

    toolchain = TOOLCHAINS[args.jetpack]
    image = args.image or toolchain.image
    build_dir = args.build_dir or toolchain.build_dir
    jetpack_flag = "" if args.jetpack == 7 else f" --jetpack {args.jetpack}"
    if not binary_path(cv_dir, build_dir).is_file():
        sys.exit(f"no simulator build of Northstar-CV in {cv_dir / build_dir}; run `nssim build-cv{jetpack_flag}` first")
    if not image_exists(image):
        sys.exit(f"Docker image {image} not found; run `nssim build-cv{jetpack_flag}` first")
    return CvContainer(cv_dir=cv_dir, image=image, build_dir=build_dir, env=_cv_env(args))


def _cv_env(args) -> dict[str, str]:
    from nssim.pf_presets import PRESETS

    env = dict(PRESETS[getattr(args, "preset", None) or "current"])
    for item in getattr(args, "cv_env", None) or []:
        name, sep, value = item.partition("=")
        if not sep or not name:
            sys.exit(f"--cv-env wants NAME=VALUE, got {item!r}")
        env[name] = value
    return env


def cmd_pftest(args) -> None:
    """Every robot type with every plate layout drives the tour; then graphs and a report."""
    from nssim.pftest import report
    from nssim.scenarios import PFTEST_COURSES, PFTEST_GEOMETRIES, PFTEST_ROBOTS, pftest

    robots = args.robots.split(",") if args.robots else list(PFTEST_ROBOTS)
    layouts = args.layouts.split(",") if args.layouts else list(PFTEST_GEOMETRIES)
    for name in robots:
        if name not in PFTEST_ROBOTS:
            sys.exit(f"unknown robot {name!r}; choose from {', '.join(PFTEST_ROBOTS)}")
    for name in layouts:
        if name not in PFTEST_GEOMETRIES:
            sys.exit(f"unknown layout {name!r}; choose from {', '.join(PFTEST_GEOMETRIES)}")
    courses = args.courses.split(",")
    for name in courses:
        if name not in PFTEST_COURSES:
            sys.exit(f"unknown course {name!r}; choose from {', '.join(PFTEST_COURSES)}")
    label = args.label or args.preset or "current"
    root = Path(args.out) if args.out else REPO_ROOT / "runs" / "pftest" / f"{dt.datetime.now():%Y%m%d_%H%M%S}_{label}"
    root.mkdir(parents=True, exist_ok=True)
    (root / "pftest.json").write_text(json.dumps({"label": label, "preset": args.preset, "cv_env": _cv_env(args),
                                                  "robots": robots, "layouts": layouts, "courses": courses, "fps": args.fps,
                                                  "others": not args.alone, "follow": args.follow}, indent=2))
    for course in courses:
        for robot in robots:
            for layout in layouts:
                cfg = _apply_common(pftest(robot, layout, others=not args.alone, follow=args.follow, fps=args.fps,
                                           course=course), args)
                run_dir = root / cfg.name
                if (run_dir / "summary.json").is_file():
                    print(f"[nssim] have {run_dir.name}", flush=True)
                    continue
                print(f"[nssim] pftest {robot} / {layout} / {course}", flush=True)
                args.out = str(run_dir)
                _execute(cfg, args, live="view" if args.view else None)
    path = report([root])
    print(f"[nssim] report: {path}")


def cmd_pftest_report(args) -> None:
    from nssim.pftest import report

    roots = [Path(p) for p in args.tests]
    out = Path(args.out) if args.out else (roots[0] if len(roots) == 1 else REPO_ROOT / "runs" / "pftest" / "compare")
    print(f"[nssim] report: {report(roots, out)}")


def cmd_eval(args) -> None:
    from nssim.eval import main

    main(args.run_dir)


def cmd_preview(args) -> None:
    import cv2
    import numpy as np

    from nssim.camera import apply_optics, demosaic_to_bgr, mosaic_rggb

    cfg = _config(args)
    cfg.frame_port = cfg.uart_port = cfg.telemetry_port = 0  # any free port; nothing connects
    runner = _runner(cfg, _cv_dir(args.cv_dir), REPO_ROOT / ".scratch" / "preview_run")
    gt, cam_pose, states = runner._ground_truth(args.time)
    # What Northstar-CV gets: lens effects, the sensor's Bayer mosaic, then its debayer.
    bgr = demosaic_to_bgr(mosaic_rggb(apply_optics(runner.scene.render(cam_pose, states), cfg.optics)))
    for target in gt["targets"]:
        for plate in target["plates"]:
            for u, v in np.asarray(plate["corners_px"]):
                if np.isfinite(u):
                    cv2.circle(bgr, (int(round(u)), int(round(v))), 3, (0, 255, 0) if plate["facing"] else (0, 0, 255), 1)
    out = Path(args.out or REPO_ROOT / ".scratch" / f"preview_{cfg.name}.png")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), bgr)
    print(f"[nssim] wrote {out}")


def cmd_frame(args) -> None:
    from nssim.debug import render_logged_frame

    out = Path(args.out or REPO_ROOT / ".scratch" / f"frame_{Path(args.run_dir).name}_{args.seq}.png")
    render_logged_frame(Path(args.run_dir), args.seq, _cv_dir(args.cv_dir), out)
    print(f"[nssim] wrote {out}")


def _add_enemy_options(parser) -> None:
    """How the enemies are built (see _apply_common)."""
    parser.add_argument("--plate-height", type=float, metavar="M",
                        help="build the enemies with this plate height offset (default 0.03, what Northstar-CV "
                        "assumes for CU); try another team's value to see the filter cope")
    parser.add_argument("--radius", type=float, metavar="M",
                        help="build the enemies with this radius, from their center to each plate (default 0.25; "
                        "drive's hero 0.3)")
    parser.add_argument("--radius-low", type=float, metavar="M",
                        help="a different radius for the low pair of plates (1 and 3), as on robots that aren't square")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="nssim", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    bc = sub.add_parser("build-cv", help="build the Docker images and Northstar-CV's simulator binary")
    bc.add_argument("--cv-dir", help="Northstar-CV checkout (default: the external/Northstar-CV submodule)")
    bc.add_argument("--cuda-arch", help="CUDA compute capability to build for, e.g. 89 (default: this machine's GPU)")
    bc.add_argument("--rebuild-images", action="store_true",
                    help="rebuild the Docker images from scratch (latest base image and packages)")
    bc.add_argument("--jetpack", type=int, choices=[6, 7], default=7,
                    help="toolchain of Northstar-CV's dev container: 7 = CUDA 13.2 on Ubuntu 24.04 (default), "
                    "6 = CUDA 12.6 on Ubuntu 22.04")
    bc.set_defaults(func=cmd_build_cv)

    # Options for anything that runs Northstar-CV in the loop.
    common = argparse.ArgumentParser(add_help=False)
    loop = common.add_argument_group("Northstar-CV")
    loop.add_argument("--cv-dir", help="Northstar-CV checkout the constants are read from, and that runs in "
                      "Docker (default: the external/Northstar-CV submodule)")
    loop.add_argument("--jetson", metavar="USER@HOST",
                      help="run Northstar-CV on the Jetson over SSH instead of Docker here (or a Host from ~/.ssh/config)")
    loop.add_argument("--jetson-dir", default="~/Northstar-CV", help="its Northstar-CV checkout on the Jetson")
    loop.add_argument("--jetson-image", metavar="IMAGE",
                      help="run it in this Docker image on the Jetson, the one its scripts/dev.sh builds "
                      "(northstar-cv:jetpack6 or northstar-cv:jetpack7); without it, natively")
    loop.add_argument("--jetson-build",
                      help="its build directory, relative to --jetson-dir (default: build, or build/jetpack6 "
                      "with --jetson-image northstar-cv:jetpack6, where scripts/dev.sh builds)")
    loop.add_argument("--harness-ip", help="this machine's address as the Jetson sees it (default: detected)")
    loop.add_argument("--no-launch", action="store_true", help="don't start Northstar-CV (it's started by hand)")
    loop.add_argument("--jetpack", type=int, choices=[6, 7], default=7,
                      help="which `nssim build-cv --jetpack` build runs in Docker (default 7)")
    loop.add_argument("--image", help="Docker image (default: the --jetpack toolchain's)")
    loop.add_argument("--build-dir", help="build directory in --cv-dir (default: the --jetpack toolchain's)")
    loop.add_argument("--no-compress", action="store_true", help="send raw Bayer frames (fast wired links)")
    loop.add_argument("--sensor-noise", metavar="READ[,SHOT]",
                      help="camera noise in 8-bit levels: read noise sd, and shot noise variance per level "
                      "(default 0.1), e.g. 2 or 2,0.15; off by default")
    loop.add_argument("--camera", metavar="FILE|ideal",
                      help="camera model: an mrcal .cameramodel file (OpenCV lens models), or ideal for the "
                      "uncalibrated pinhole camera (default: nssim/camera/calibration/camera-0.cameramodel)")
    loop.add_argument("--terrain", choices=["flat", "field", "highland"],
                      help="ground the enemies drive on: flat floor, the field's ramps and platform, or a made-up "
                      "0.5 m highland (default: the scenario's; nssim drive uses field)")
    loop.add_argument("--preset", choices=sorted(__import__("nssim.pf_presets", fromlist=["PRESETS"]).PRESETS),
                      help="a named set of tracker switches for Northstar-CV in Docker here (see nssim/pf_presets.py); "
                      "--cv-env adds to it")
    loop.add_argument("--cv-env", action="append", metavar="NAME=VALUE",
                      help="environment variable for Northstar-CV in Docker here, e.g. PF_RELABEL_AT_ZERO=1 (repeatable)")
    _add_enemy_options(loop)
    loop.add_argument("--out", help="run directory (default: runs/<time>_<scenario>)")
    loop.add_argument("--dashboard", action="store_true", help="serve a live dashboard to browsers (any device)")
    loop.add_argument("--dashboard-port", type=int, default=8050, metavar="PORT")

    run = sub.add_parser("run", parents=[common], help="run a scenario with Northstar-CV in the loop")
    run.add_argument("scenario")
    run.add_argument("--duration", type=float)
    run.add_argument("--fps", type=float)
    run.add_argument("--turret", choices=["hold", "ideal", "second_order"])
    run.add_argument("--omega", type=float, metavar="RAD_S", help="the enemies' spin rate (scripted scenarios)")
    run.add_argument("--spin0", type=float, metavar="DEG", help="turn the enemies' starting angle by this much")
    run.add_argument("--view", action="store_true", help="watch it live in a 3D viewer (paced to real time)")
    run.add_argument("--no-cv-window", action="store_true", help="with --view: skip the camera window")
    run.set_defaults(func=cmd_run)

    dr = sub.add_parser("drive", parents=[common], help="drive the enemy (and our robot) live while Northstar-CV tracks it")
    dr.add_argument("--distance", type=float, default=3.0, help="starting distance to the enemy (m)")
    dr.add_argument("--enemies", type=int, default=1, choices=[1, 2, 3],
                    help="infantry, + hero, + sentry (Shift / Ctrl drive the 2nd / 3rd, as in TR's sim)")
    dr.add_argument("--speed", type=float, default=0.6, help="m/s while a move key is held (TR's default 0.6)")
    dr.add_argument("--max-spin", type=float, default=4.5, help="rad/s for spin key 1 / 9 (TR's default 4.5)")
    dr.add_argument("--fps", type=float, help="camera frame rate (default 50; 166 runs in slow motion)")
    dr.add_argument("--turret", choices=["hold", "ideal", "second_order"])
    dr.add_argument("--no-cv-window", action="store_true", help="skip the window with the CV's camera image")
    dr.set_defaults(func=cmd_drive)

    pt = sub.add_parser("pftest", parents=[common], help="tracker test: each robot type and plate layout drives a tour "
                        "while changing its spin; writes graphs and a report")
    pt.add_argument("--robots", help="comma-separated: infantry,hero,sentry (default all)")
    pt.add_argument("--layouts", help="comma-separated: oval_offset,round_offset,oval_flat,round_flat (default all)")
    pt.add_argument("--courses", default="tour",
                    help="comma-separated: tour (on the floor), ramp (the field's ramps and platform), "
                         "highland (a made-up 0.5 m highland) (default tour)")
    pt.add_argument("--fps", type=float, default=1e6 / 6000, help="camera frame rate (default 166; 50 is ~3x faster)")
    pt.add_argument("--alone", action="store_true", help="only the robot under test (default: the other two drive beside it)")
    pt.add_argument("--follow", choices=["truth", "cv"], default="truth",
                    help="the turret follows the robot under test (truth, default) or the CV's aim")
    pt.add_argument("--view", action="store_true", help="watch each run in the 3D viewer (paced to real time)")
    pt.add_argument("--no-cv-window", action="store_true", help="with --view: skip the camera window")
    pt.add_argument("--label", help="name for this test in reports (default: the preset)")
    pt.set_defaults(func=cmd_pftest)

    ptr = sub.add_parser("pftest-report", help="graphs and report for pftest runs; with several, a comparison")
    ptr.add_argument("tests", nargs="+", help="pftest folders (runs/pftest/...)")
    ptr.add_argument("--out", help="where the comparison goes (default runs/pftest/compare)")
    ptr.set_defaults(func=cmd_pftest_report)

    db = sub.add_parser("dashboard", help="look through a recorded run in the dashboard")
    db.add_argument("run_dir")
    db.add_argument("--port", type=int, default=8050)
    db.add_argument("--cv-dir")
    db.set_defaults(func=cmd_dashboard)

    ev = sub.add_parser("eval", help="evaluate a run directory")
    ev.add_argument("run_dir")
    ev.set_defaults(func=cmd_eval)

    pv = sub.add_parser("preview", help="render one frame of a scenario to a PNG")
    pv.add_argument("scenario")
    pv.add_argument("--time", type=float, default=0.0)
    pv.add_argument("--cv-dir")
    pv.add_argument("--out")
    _add_enemy_options(pv)
    pv.set_defaults(func=cmd_preview)

    fr = sub.add_parser("frame", help="re-render a logged frame with ground truth and detections")
    fr.add_argument("run_dir")
    fr.add_argument("seq", type=int)
    fr.add_argument("--cv-dir")
    fr.add_argument("--out")
    fr.set_defaults(func=cmd_frame)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
