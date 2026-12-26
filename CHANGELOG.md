## v0.2.7.0
- Open Mutations without automatic rendering; retain the latest eight mutation thumbnails and source flame for the current app session. New Mutations explicitly generates from the current main flame.
- Keep completed tiles after cancellation and prevent overlapping mutation jobs when reopening during cleanup.

## v0.2.6.9
- Bounded raw histogram density diagnostics for retained export pixels, before tonemapping. No rendering math changes.

## v0.2.6.8
- Diagnostic-only export DE uniforms and native retained tile luminance histograms; no rendering math changes.

## v0.2.6.7
- Adaptive scissored export tonemap passes and bounded texture readback strips; preserve full histogram and intermediate texture.

## v0.2.6.6
- Separate export tonemap and copy fences, release export textures after readback, suspend renderer on invalid opaque readback.

## v0.2.6.5
- Dynamic shared histogram banks, experimental 64 MiB aggregate budget, automatic eligibility and explicit opt-out.
- Shared compute and finalization progress labels; adjusted shared dispatch calibration.

## v0.2.6.4

- Experimental opt-in two-bank shared GPU histogram for eligible non-solid tiled exports (`?sharedExport=1`).
- Compute once, copy padded tile regions into existing tonemap pipeline. Limit shared histogram to 40 MiB total and 24 MiB per bank. Existing tiling remains default.
- Hash aggregation research remains separate from runtime path.

## v0.2.6.3

- Tune tiled export dispatch calibration and retain useful calibration across tiles.
- Report tile plan, per-tile duration and rolling ETA.
- Retain 24 MiB Adreno 6xx budget and full per-tile sample density; shared accumulation remains future work.

## v0.2.6.2

- Experimental 24 MiB Adreno 6xx export tile budget; preserve full output dimensions.
- Sample offscreen histogram before tonemapping; reject opaque zero-alpha readbacks.
- Preview calibration cooldown and conservative growth.

## v0.2.6.1

- Experimental 16,384 walkers for single-layer non-solid offscreen exports; retain mutation budgets and full solid/multilayer populations.
- Aggregate offscreen throughput and pixel validation diagnostics; smoother iteration growth and guarded resume completion.

## v0.2.6.0

- Auto preview uses a 500–1000 ms passive presentation interval based on estimated presentation cost; recent resets retain responsive cadence.
- Correct latency-driven iteration reductions so they cannot increase workload.
- Drain region work before completion and gate live preview on an export-resume queue fence.
- Retain experimental FPS override and existing output resolution/quality controls.

## v0.2.5.9

- Experimental live presentation FPS selector (Auto, 1/2/5/10/15/30, Unlimited), default Auto each session.
- Count submitted and completed preview presentations and report completed presentation rate.
- Ensure final presentation after accumulation stops; preserve bounded queue and compute calibration.

## v0.2.5.8

- Add persistent live preview walker selection, with full population fallback for solid and multilayer flames.
- Record five-second completed-work throughput, mean/peak queue fence latency and presentation estimate; distinguish nominal and post-fuse iterations.
- Smooth adaptive calibration and separate history by shader and population. Ignore completion statistics from superseded accumulations.
- Reset Engine timeout to unlimited.

## v0.2.5.7

- Reduce active walkers for single-layer non-solid mutation probes (4096), Fast/Balanced thumbnails (8192), Detailed thumbnails (16384).
- Preserve full walker population for solid, multi-layer, live and export rendering; retain allocated buffers and shader pipeline compatibility.
- Account for active walker count in reseeding, sample budget, dispatch and calibration; clamp final iteration count and log region walker budgets.

## v0.2.5.6

- Cache up to 12 exact WGSL compute pipelines per renderer and retain measured preview/offscreen iteration calibration.
- Shorten non-solid mutation acceptance probe burn-in from 200 to 50 iterations per walker; final thumbnails and exports unchanged.
- Default live timeout to zero in render settings; preserve explicit saved preferences.
- Sample repetitive compute diagnostic events and retain up to 1000 events.

## v0.2.5.5

- Await asynchronous flame pipeline compilation and distinguish precompile and initialization queue drains.
- Prevent live and region compute from using an unready pipeline; discard superseded compilation results.
- Disable the default 30-second live preview cutoff; retain target SPP convergence.

## v0.2.5.4

- Specialize weighting field noise functions by selected algorithm and retain only reachable helpers. Include field type in flame signature.
- Slow preview calibration growth to reduce oscillation.

## v0.2.5.3

- Calibrate live compute from one iteration per walker, adapt on completed queue latency, and bound live frame submissions including presentation.
- Preserve offscreen quality and existing diagnostics; report calibration adjustments and frame drains.

## v0.2.5.2

- Track bounded live-preview compute submissions and queue fences, including raw latency and shader identity.
- Record intentional live rendering time limits separately from device loss.
- Include current flame and preview evidence in device-loss reports.

## v0.2.5.1

- Shader fingerprint, variation context, compilation timing, GPU adapter metadata and offscreen stage profiling. Records active workload on device loss; slow compute queue events and cumulative counters. No workload or recovery changes.

## v0.2.5.0

- Local diagnostic journal with five-second snapshots, GPU errors and device loss reports, mutation/export events, and downloadable current/previous/crash logs. No recovery or rendering policy changes. Referenced buffer bytes are estimates, not physical GPU memory.

## [0.2.4.1] — Development preview

- Combine single-image Save and format selector into a compact split button with native dropdown. Keep compression controls and batch format selection unchanged.

## [0.2.4.0] — Development preview

- Add PNG, JPEG and WebP still-image export for single and batch jobs, with persistent format and compression preferences. JPEG disables transparency; PNG retains embedded flame metadata. Validate encoded MIME type to avoid mislabeled fallback files.

## [0.2.3.7] — Development preview

- Limit live preview to 768 pixels on the longest side, preserving aspect ratio and full export dimensions. Release cached offscreen GPU allocations before and after mutation populations. Prevent adopting thumbnails during active generation and report mutation failures/device loss explicitly. GPU recovery still requires reload after device loss.

## [0.2.3.6] — Development preview

- Add persistent Fast, Balanced (default), and Detailed mutation preview presets. Cache center thumbnails per quality and the reference probe within each dialog session. Report elapsed population generation time. Prevent overlapping refresh requests. Candidate acceptance unchanged.

## [0.2.3.5] — Development preview

- Persist output resolution dimensions, preset and aspect ratio lock locally across sessions. Restore exact dimensions, including multiplier presets; fall back to 1080p when storage is missing or invalid.

## [0.2.3.4] — Development preview

- Move mutation captions below square thumbnails, preserve the three-column population and center highlight, and allow a taller scrollable mutation dialog. No mutation algorithm changes.

## [0.2.3.3] — Development preview

- Move the shared status bar to a permanent full-width footer independent of settings visibility and orientation. Compact idle height; retain progress, cancellation and notifications. Hide in gallery mode. Device testing pending.

## [0.2.3.2] — Development preview

- Remove the developer-oriented Update toolbar button and notification. Keep version label, service worker registration and offline support unchanged.

## [0.2.3.1] — Development preview

- Use the existing bottom-mounted settings layout in portrait orientation, including tablets wider than 700 CSS pixels. Preserve landscape layout and existing narrow-screen behavior. Rotation testing pending.

## [0.2.3] — Development preview

- Consolidate preview, PNG, video, batch and shared toast notifications into a status area above the control tabs. Active operations take priority over preview stats.
- Remove separate PNG and video status displays; preserve batch per-file results and existing dialogs. UI testing pending.

## [0.2.2] — Development preview

- Move preview status and quality progress outside the image into a fixed-height strip.
- Integrate single PNG export progress, ETA, cancellation and result messages into Files; remove its floating progress toast.
- Move update-ready notification into toolbar. Rendering engine unchanged. Mobile and export regression testing pending.

## [0.2.1.1] — Development preview

- Reduce section padding, heading margins and disclosure action spacing; remove redundant section divider lines in control tabs.
- Preserve disclosure behavior and toolbar layout. Mobile visual verification pending.

## [0.2.1] — Development preview

- Standardize section disclosures across five control tabs with visible directional chevrons, keyboard-accessible headings, remembered states and per-tab expand/collapse all.
- Preserve existing transform disclosure defaults on first use; rendering engine and toolbar layout unchanged.
- UI regression testing pending.

## [0.2.0.1] — Development preview

- Move version label to secondary toolbar; group Randomize, Mutate, Undo and Redo together.
- Right-align secondary actions on narrow screens; preserve flame name in a separate row.

# Changelog

Notable changes to this WilderFire fork are documented here. Version headings distinguish released versions from development candidates.

## [0.2.0] — Development preview (unreleased)

- Single unified control panel with Transform, Render, Gradient, Animation and Files tabs.
- Retain Randomize, generator options, Mutate and existing toolbar actions; AI opens in a dialog.
- Remember selected tab; responsive bottom panel on narrow screens, right panel otherwise.
- Visible version label; resolution and export controls moved to Files.
- Rendering engine unchanged. Device layout validation pending.

## [0.1.4.5] — Development preview (unreleased)

- Remove artificial tile cap and manual selector; single and batch PNG exports use GPU-reported limits automatically.
- Retain rectangular planning and adaptive scheduling to isolate the tile-cap regression.
- Controlled 3840×2160 Good batch benchmark before fix: original 27 s, modified 64 s. Retest pending.

## [0.1.4.4] — Development preview (unreleased)

- Rectangular tile planner minimizes full-image sampling repetitions within padded GPU limits.
- Display effective tile dimensions, pass count, GPU cell limit and nominal sampling throughput.
- Wrap export controls and throttle progress UI updates to four per second.
- Mobile validation pending.

## [0.1.4.3] — Development preview (unreleased)

- Adaptive export iterations and dispatch chunks, tracking total requested samples.
- Configurable tile cap (1024–4096, default 2048), bounded by GPU limits.
- Draft and Quick presets, editable SPP, elapsed time and estimated remaining time.
- Cancellation between ordinary render submissions; motion blur cancellation remains limited.
- User confirmed 4096×2304 PNG at 700 SPP saves and opens; 96% after 8m18s with 3072 cap. 4096 cap showed no noticeable ETA improvement.

## [0.1.4.2] — Development preview (unreleased)

### Fixed
- Offscreen rendering uses at most eight iterations per dispatch and adaptive chunks of one to four dispatches, retaining the requested sample target.
- Drain pending GPU work before export; detect device loss, stop live frame submissions and report export stage.
- Release readback buffer on failure.
- Device testing pending; export may take longer. GPU watchdog hypothesis remains unconfirmed.

## [0.1.4.1] — Development preview (unreleased)

### Fixed
- Internal preview retains its aspect-matched resolution across sidebar changes, capped at 1024 pixels on the longest side.
- Single Save PNG action exports selected output dimensions; removed preview-only PNG action.
- Conservative 1024-pixel GPU export tile cap and reload guidance on device loss.
- Mobile validation pending; smaller tiles can increase render time and disable single-tile motion blur for larger images.

## [0.1.4] — Development preview (unreleased)

### Added
- Independent still-image width and height, optional aspect lock, presets and megapixel readout.
- Centered aspect-matched preview and transform overlay, limited to viewport and output dimensions.
- Exact selected dimensions for Hi-res PNG; Preview PNG retains quick preview capture.
- Initial 1920×1080 output; provisional limits of 16384 pixels per side and 64 Mi pixels total. Device canvas limits may be lower.
- Batch and animation export controls unchanged.

### Validation
- Automated build and mobile preview/export testing pending.

## [0.1.3.4] — Development preview (unreleased)

### Fixed
- Center X/Y slider ranges now double symmetrically when an endpoint is reached and the drag is committed.
- Typed and externally updated coordinates expand to the next larger doubled range instead of becoming the endpoint.
- Live dragging retains the current scale until release; the selected coordinate is preserved.
- User confirmed progressive camera range expansion works as expected.

## [0.1.3.3] — Development preview (unreleased)

### Added
- Center X and Center Y sliders aligned with existing camera controls.
- Initial slider range −2 to +2, expanding symmetrically when larger coordinates are entered or loaded or reached by canvas panning; manual numeric entry remains unrestricted.
- Existing sign reversal and camera synchronization retained.

### Validation
- Automated build and mobile testing pending.

## [0.1.3.2] — Development preview (unreleased)

### Fixed
- Moved sign toggles immediately left of numeric fields and reserved an equal-width invisible spacer on unsigned slider rows.
- Preserved numeric field widths and sign behavior; mobile alignment verification pending.

## [0.1.3.1] — Development preview (unreleased)

### Fixed
- Added compact sign reversal buttons to signed shared sliders and camera coordinates/controls to accommodate mobile keyboards without a minus key.
- Sign reversal respects existing bounds; positive-only controls remain unchanged.

### Validation
- Automated build and mobile layout/sign-entry testing pending.

## [0.1.3] — Development preview (unreleased)

### Added
- Editable numeric fields in the shared slider component, retaining slider interaction and parameter bounds.
- Invalid entries restore the previous value; integer-step controls reject fractional input.

### Validation
- CI and Build WilderFire passed; pull request #3 merged.
- 2026-11-27: User confirmed editable fields work in Depth of Field, Tone and Engine after the deployed application updated.
- Initial update delay was consistent with caching, but its cause was not independently verified.
- User confirmed bidirectional slider/field synchronization, viewport updates, integer validation, field sizing and continued camera operation.
- Known mobile issue: user cannot enter a negative sign using the phone numeric keyboard; cause not independently verified.
- Independent sliders, converted display units and detailed numeric precision remain to be audited.

## [0.1.2] — Development preview (unreleased)

### Added
- Editable Center X and Center Y coordinates, synchronized with canvas navigation.
- Direct numeric entry alongside all six existing camera sliders.
- Numeric validation and zoom range aligned with canvas navigation (0.02–64×).

### Validation
- Automated CI and Build WilderFire workflows passed; pull request #2 merged.
- 2026-11-27: User confirmed deployed camera controls are present and editable, and flame files save and reload in WilderFire Dev and JWildfire Mini.
- Detailed slider/canvas synchronization, numeric precision and desktop JWildfire compatibility remain to be explicitly verified.

## [0.1.1] — Release candidate (unreleased)

### Added
- Automated TypeScript checks, Vitest tests, production builds, and build artifacts through GitHub Actions.
- Automated GitHub Pages deployment for the development branch.
- Separate WilderFire Dev PWA identity, allowing installation alongside the original application.

### Fixed
- Export palette hexadecimal values in uppercase for JWildfire Mini compatibility (`bfd14f7`).
- Use a generic binary MIME type for `.flame` downloads to prevent Android from appending `.xml`; XML file contents remain unchanged (`6529740`).
- Support deployment under a GitHub Pages subdirectory, including manifest paths, service worker registration, and scoped caches.

### Validation — 2026-11-24
User-reported acceptance tests:
- [x] Application loads without errors.
- [x] Random fractals generate and render.
- [x] Sample fractals load correctly.
- [x] Flame export succeeds.
- [x] Exported flames open in JWildfire Mini without manual editing or renaming.
- [x] Application installs as WilderFire Dev.
- [x] Original WilderFire remains installed.
- [x] Application launches offline.
- [ ] Desktop JWildfire import and rendering.
- [ ] Desktop JWildfire round-trip compatibility.

### Release status
All eight initial acceptance tests passed. Desktop compatibility testing remains pending. No v0.1.1 release tag has been published; the version heading is a proposed release milestone.

## [0.1.0] — Upstream baseline

Original WilderFire application inherited from [thepacket/wilderfire](https://github.com/thepacket/wilderfire).
