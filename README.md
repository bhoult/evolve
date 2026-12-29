# evolve

Made by Claude Opus 5.5, instigated by [Brandon Hoult](https://hoult.co).

A 3D evolution simulator. Creatures with randomly built bodies (segmented trunks, multi-jointed
legs, arms, tentacles and paddles) live on an island in an ocean, with hills, plants, weather and a
day/night cycle. Each one is driven by a neural network. They search for food and water, breed,
fight and eat the remains, and over generations they learn to move their bodies to get around,
on land and in the water. Everything physical runs through a real physics engine.

![overview: the island under broken clouds, with the parameter and statistics panels](docs/overview.png)

![following a creature: its inspector and a live diagram of its brain](docs/inspector.png)

![a storm: rain, haze, surf and lightning](docs/storm.png)

![the director at sunset, hands-free](docs/director.png)

![the zoo: side views of every stored creature, and the selected one in 3D](docs/zoo.png)

## Run it

```
cargo run --release -p evolve
```

The first build compiles Bevy and takes a few minutes. Options:

```
cargo run --release -p evolve -- --load ~/.local/share/evolve/saves/world.evo
cargo run --release -p evolve -- --seed 42 --speed 4 --set min_population=80 --set water_level=8
```

For a copy to keep and run for hours, `cargo build --profile dist -p evolve` optimizes across all
crates at once and puts the app in `target/dist/`. It takes much longer to build. In the headless
runner its steps took 13–14 % less time than a release build's with about 75 creatures and 4 % less
with about 350, and the worlds came out the same.

Sound needs the ALSA development files to build (`sudo apt install libasound2-dev` on
Debian/Ubuntu). Without them, the build fails rather than running silently.

The first start of a new version takes some seconds longer, as the graphics driver prepares the
shaders; a cover says so until the island can be drawn whole, and while a world given with `--load` is
read.

The window opens through XWayland. For a native Wayland window, install `libwayland-dev` and
build with `--features wayland`.

`tools/install-desktop.sh` adds evolve to the desktop's applications
(`~/.local/share/applications/evolve.desktop`, running this checkout's release build from the
checkout). The desktop finds that entry by the window's app id, `evolve`, for its name and icon in
the dock. The icon, `assets/icon.png`, is a render of the scene `assets/icon.json` by a separate
SDF ray tracer, ray (`RAY=path/to/ray python3 tools/make-icon.py`).

For ray-traced lighting (experimental, through Bevy Solari; it needs a GPU with hardware ray
tracing), build with `--features raytracing` and run with `--raytracing`. Sun shadows and light
bounced off the ground are then traced; water, rain, the sky and the lights of miracles aren't.
The renderer shares the GPU with the creatures' brains, so the simulation runs slower with it, and
it draws at most 12 frames a second. It's rough: shadows come out nearly black, creatures are
speckled, and trees stand still.

A fresh world starts with random bodies that mostly flail and starve. Real walking usually
appears after 40–60 simulated minutes, which is a few minutes of wall time at **Max** speed. To
skip ahead, evolve a world with the headless runner, which runs as fast as the CPU allows, prints
progress, and saves the result for the app to load:

```
cargo run --release -p evolve-sim --bin evolve-headless -- --minutes 120 --report 300 --save ~/.local/share/evolve/saves/evolved.evo
```

## Controls

| | |
|---|---|
| Right-drag / middle-drag / scroll | orbit / pan / zoom toward the cursor |
| WASD or the arrow keys, Q/E | move, turn; with Shift, faster (and the farther out the camera is, the faster it goes) |
| Home | back to a view of the whole island |
| F | follow the selected creature (opens its brain view); from farther out than 60 m, with it well off the middle of the view, the camera closes in to 25 m |
| C | director: the camera runs itself (any camera input takes over again) |
| M | mute; the volume slider is in the toolbar |
| 1-8 | tools: select and drag, plant food, meat, rock, boulder, drop creature, remove, stones (the powers are in the Powers menu). A ring on the ground shows how far the one in hand reaches |
| Left click | use the tool. With Select, click a creature to inspect it, or hold and drag to carry it, or a boulder (scroll lifts it). What a click would take is ringed and named under the cursor; within about 9 pixels of a creature (on a screen 900 high) is close enough |
| Space twice, Space, `.` | pause (one press only asks: Space is easy to hit by mistake), run again, single step |
| + / - | speed (¼× up to Max) |
| F5 / F9 | quick save / quick load (it asks first, and says how old the save is; F9 again says yes, once the question has been in view for a second and a half) |
| F12 | save a picture of the window |
| R or F10 | start / stop recording a video (also the Record button, in the toolbar and in the director's bar) |
| H | help: a guide to the controls and to every dynamic of the world |
| Delete, Esc | remove the selected creature; let it go (so does closing its inspector) |

**The toolbar.** On the left: Pause, Step, Speed, and how long the world has run and how fast.
On the right: Director, Record and the sound; Save / Load and New world… (both ask before they
replace the world on screen); then the windows: Zoo, Reports, Computer, Settings and Help. A
button that opens a window stays lit while it's open, and every control says what it does, and
its key, when hovered. The second row holds the tools (keys 1 to 8), the Powers menu, the
creature coloring, Follow selected and the clock. In a narrow window, or with bigger text, the
right half moves to rows of its own.

**Keys and focus.** The single-key shortcuts work whenever nothing is being typed. Tab goes from
control to control (ringed in brass); Space and Enter then press that control, and Space pauses
again once Esc or a click elsewhere lets go of it. Esc puts away an open menu or question before
it lets a creature go.

**Windows** open clear of the panels where there's room and over a whole panel where there isn't,
and can be moved and resized. When the app's window changes size they go back to their opening
places, laid out for the new size.

**The director** (toolbar button, C, or start with `--director`) is a camera for just watching.
- *What it picks:* it looks for something worth seeing and frames it. Candidates are a kill, a
  birth, the first of a new generation, a fight, a creature in trouble in the water, a splash, the
  best swimmer, the fastest steady walker, the most evolved creature, the biggest brain, the
  strangest body, or the island itself at sunrise, at sunset, at night and in storms.
- *How it moves:* it circles the subject slowly, then glides to the next thing, flying up and over
  for long moves, higher where trees stand in the way; where every way there is full of leaves it
  cuts instead. Creatures under water are filmed from above, more steeply the deeper they are. It
  follows the subject's center of mass on a damped spring (as does F), so a
  creature thrashing about doesn't shake the view.
- *Pace:* each shot gets its own length, mostly 10 to 25 seconds, and now and then it lingers two
  or three times as long. A caption comes up once the camera is nearly there. Captions fade after about 10 seconds, so a long shot has a clean screen.
- *Variety:* it avoids repeating itself, and once a shot is half over it cuts away for a kill or
  a record somewhere else (births are too common to cut in for).
- *Paused:* a notice at the top of the screen says so (Space runs it again).
- *Screen:* a caption says what you're looking at, and the panels hide for a clean screen (tick
  "Panels" to keep them; its bar then holds only that tick, as the toolbar has the rest).
  Captions sit at the lower left.
- *Taking over:* moving the camera yourself, or pressing C, hands control back.

**Sound** is synthesized as it plays; there are no sound files.
- *Ambience:* wind that rises with the weather and the camera's height, in gusts, with leaves
  rustling when trees are near, and quieter at night; rain, with single drops over the wash; surf
  where the view takes in the shoreline, wave by wave, from the side the water is on; and streams
  near the camera. What happens under water sounds muffled. There are no birds or insects here; the only
  voices are the creatures' own.
- *Thunder:* follows each lightning flash after the time sound takes to travel from it, with a
  crack when close, plus distant rumbles in storms.
- *Calls:* each creature's calls in its genetic voice, cried through a throat and a mouth: deep
  from a big body and high from a small one, wavering or steady, clean or rasping, gliding up or
  down with the pitch its brain picks.
- *Events:* thuds when bodies hit the ground (louder for harder falls, deeper for heavier parts;
  one fall is one thud, however many limbs land, and many at once count for less),
  bites, kills, birth chimes, a rising arpeggio for a new generation (in the chimes' own
  scale), splashes and drowning bubbles.
- *Powers:* a great wave roars from wherever its crest is, a totem goes in with a deep drum and a
  hum that tells what it stirs, and new land comes down with a low boom.
- *Distance:* events are full strength within 6 m of the camera and fade as 1/distance beyond:
  10 times quieter at 60 m, as sound does in open air. They come from where they happen (left or
  right). With distance they also lose their highs and echo more.
- *Balance:* every sound has a target loudness, measured by a test with the broadcast loudness
  standard (ITU BS.1770, LUFS) and kept within 1.5 dB. Explosions are loudest (−10), then
  close thunder (−12), kills and bites (about −16), hard landings (−19), splashes (−20), and a gale (−22).
  Streams sit under them at −26 and heavy rain at −27. When too much sounds at once the quietest
  gives way, and a limiter keeps the sum from clipping.
- *Device:* plays through PipeWire or PulseAudio when available, so it follows the desktop's
  choice of speakers, and reconnects by itself if the device reports an error, or stops asking for
  sound for 4 seconds after it had started. A device that opens and never plays is given up after
  a minute, for the next best.
- *Controls:* M or the toolbar mutes; the slider next to it sets the volume. `--mute` starts
  silent, and screenshot runs are always silent.

**The clock**, at the right end of the toolbar and at the top of the director's view, shows the day (counting from the world's
first) and the time of day, with a small dial of where the sun or the moon stands.

**Powers.** The Powers menu on the toolbar's second row calls down acts of god on the island
(the one in hand shows on its button).
- *Call a storm* brings a storm over the whole island for four minutes: it builds over half a minute
  to a downpour and a gale with lightning, and dies away over the last 45 seconds. The menu then
  offers to calm it early (the time left also shows beside the menu). Plants grow faster in it,
  streams swell and lakes fill. A saved world keeps its storm.
- *Meteor*: click a spot and a meteor streaks down onto it, roaring, trailing fire and
  smoke. It blasts out a crater 4 m across the bowl, its earth thrown up into a rim (earth is
  conserved, and the crater can't go deeper than `dig_depth`), kills whatever it lands on, hurts
  and throws everything within 16 m (up and away, harder the closer), scatters boulders, and
  burns the plants nearby. A shock ring races out over the ground, a fireball rolls up and cools
  into a mushroom of smoke, dust billows out along the ground and rocks fly, trailing smoke,
  the view jolts, and the crater burns for a while. Creatures thrown by it land unhurt by the
  landing itself: nothing in the world takes fall damage.
- *Whirlwind*: click a spot and a whirlwind touches down there. It spins up in place over
  a few seconds, then wanders the island for 25 seconds, turning back from the sea and the
  world's edge. Its air circles the core at up to 22 m/s, draws inward and rises through the
  middle: every body part within 14 m is dragged toward that air, and in the core it's held up
  against its weight, so creatures and boulders are lifted, whirled round a few meters up and
  flung out (the lift fades between 6 and 18 m up). It tears up the plants and meat in its path,
  roars as it nears the camera, and is drawn as a funnel of dust with debris and leaves circling
  low and a cloud churned up at its foot. A saved world keeps its whirlwinds.
- *Raise land / Lower land*: hold and sweep (the brush slider sets how wide) to lift or sink the
  land about 2 m a second at the brush's middle. Out of the sea, raised land is new land; sunk
  below it, the sea comes in. This is the world remade, so creatures dig relative to the new
  ground.
- *Spring*: click to make an eternal spring. It pours out a stream as big as a hillside of 3,000
  m² gives in steady rain, whatever the weather. Its water creeps downhill at about half a meter
  a second into the first hollow in its way and fills it (about 0.35 m³ a second, a pond within
  minutes); only when that is full does it spill over the rim and run on, into the next hollow
  or down to the sea, wearing a channel wherever it runs.
  Click a spring to stop it. Springs gush and froth where they rise, and saves keep them.
- *Earthquake*: click a spot and the land splits across your view through it: a jagged crack of
  raw earth up to 3 m deep opens, the ground on one side heaves up nearly a meter, dust bursts
  from it, and for six seconds everything within 70 m shakes (and so does the view).
- *Land from the sky*: click a spot and a ragged clod of earth topped with grass tumbles down onto
  it, trailing dust, and more dust races out from under it. A hill 9 m across rises where it lands,
  standing out of the sea if it fell into it, so it adds to the island. It crushes what it lands on
  and throws what's near.
- *Manna*: click a spot and food falls from heaven: sixteen full-grown plants
  scattered over a circle 12 m across, under a soft shaft of golden light, with golden flakes
  drifting down and a ring of light opening over the ground, to a choir.
- *Tsunami*: click a shore and a great wave rolls in from the open sea beyond it, toward the
  island's middle, at 12 m/s: about 7 m high at sea, it builds over the first seconds and is spent
  by the end of its 24. Its water stands up to the crest's height over the ground it reaches
  (higher ground stays dry), and in it creatures float and hold their breath, and are carried
  off: water drag is against the wave's own flow, so it sweeps along what it covers. Plants and
  meat under more than 0.8 m of it are washed away. Drawn as a wall of water, green where the light
  comes through its top, with a foaming crest and lacy foam on the flood behind it, spray and foam
  thrown off it wherever it's above ground, to a deep roar.
- *Totem*: pick love, war or fear beside the tools, then click to raise one (click a totem to take
  it down). It sways every creature within 16 m (fully over the inner half), overriding its own
  leanings:
  - *Love*: the mating drive fills, the wait between matings shrinks to a second or two, the urge to
    mate is turned on, and caution about being fed enough is forgotten. Each child still has to be
    paid for, so love can't make energy from nothing.
  - *War*: the urge to bite is turned on, and each is drawn toward the nearest other creature.
  - *Fear*: it hurts and it feels bad, creatures sense where it stands, and every step away from
    it is a relief (a reward, so they learn to run). It doesn't move them: whether they get away
    is up to their own legs.
  - Totems are carved and painted poles that rise out of the ground, with a glowing head (a pink
    heart, a red spiked ball or a violet wisp) and what they stir drifting round it; a ring of
    light on the ground marks their reach. Saves keep them.

**Miracles.** When the hand of god (you) touches a creature, it shows.
- *Feed* is a blessing: a shaft of golden light comes down from the sky onto the creature, which
  glows in it while golden motes rise around it and fall down the shaft, to a choir's chord. A
  ring of light opens over the ground from it.
- *Kill* is a smite: lightning out of a clear sky strikes it, a branching bolt that flickers (with the
  flash and the thunder of a strike that close), sparks fly, and fire burns where it fell, shedding
  embers and smoke, for a few seconds.
- *Remove* takes it up: a white shaft, and a rush of light rising away with it.
- *Blessing of heaven* (the creature inspector, on and off): the creature glows gold and can't
  die (hunger, wounds, drowning, thirst and age leave it at half its energy and health instead;
  Kill lifts the blessing first, Remove still takes it), and every simulated hour
  (`heaven_mutation_interval`) it's remade where it stands from a mutated copy of its genome: a
  new body and brain, the same creature otherwise.
- Each casts real light on the ground around it, so they glow best at night, and they keep their
  colors through the night's cool grading. With the lightning checkbox off (in Graphics), a smite
  still strikes but doesn't flash the whole sky.
- `--miracle KIND:N` (with `--select-first` and `--screenshot`) works one on or near the selected
  creature (the one nearest the middle of the view if none is) N frames before the screenshot:
  bless, smite, take, meteor, whirl, quake, land, spring, manna, love, war, fear or tsunami.

**Leaders** (in the right panel) names who's ahead right now: top score, oldest, most evolved,
biggest brain, fastest, farthest travelled, biggest eater, most children, best hunter, heaviest
and best swimmer. Click one to go and follow it.

**Recording.** R, F10 or the Record button (in the toolbar, and in the director's bar when the
panels are hidden) records the window to
`~/Videos/evolve-<date>-<time>.mp4`, with whatever panels and overlays are showing, at 30 frames
a second in real time. It encodes on the GPU (NVENC) through `ffmpeg`, falling back to x264, and
drops frames rather than slowing the app if encoding falls behind; if it can't keep up, the app
says so. A window that has been resized starts a new file. `--record FILE` records from launch.
The video has the sound too, even when the app is muted or there's no sound device: it's worked
out a second time, for the video. A video that was cut off (a power cut, say) still plays up to
its last second or so. Recording ends by itself, and says why, when under 20 GB are left on the
disk the worlds are saved on, or under 1 GB on another.

**The brain view** opens when you follow a creature (F, or Follow in its inspector), or with the
inspector's Brain view button.
- *Layout:* the senses its body uses are on the left and the actions it can take on the right. The
  hidden neurons most tied to them sit in a ring between (40 at first).
- *Connections:* the strongest connections are drawn in orange (excite) or blue (inhibit), thicker
  for stronger weights and brighter while signal is flowing through them.
- *Sliders:* how many neurons and connections each tab shows, remembered while the app runs:
  the Network tab up to every neuron and 10,000 connections, the Neural tab up to 300 neurons
  and 2,000 connections (tissue is costly to grow). Connections come strongest first, the budget
  shared among senses into neurons, neurons into neurons, and neurons into actions by how many
  of each there are among the neurons shown (their sizes can't be compared: a big brain's
  neuron-to-neuron weights are an order of magnitude smaller than its sense weights). The app
  asks the simulation for just that much (wiring.rs), and for nothing while the view is closed.
- *Live:* nodes light up with their current activity. Hover a node for its name and value.
- *Neural tab:* the same brain drawn as living tissue (neural_view.rs). Sensory neurons with
  receptor endings sit on the left, hidden neurons with branching dendrites in the middle, and
  motor neurons on the right, their axons ending in end plates on the muscle they drive. Each
  neuron fires as often as it is active. Spikes run down its axons to synapses, warm where they
  excite and cool where they inhibit, and the next cell body glows as they arrive. Thicker axons
  are stronger connections. `--neural-view` with `--select-first` opens it, for screenshots.
- *3D tab:* the whole brain (brain3d.rs). Every hidden neuron is a point in a brain-shaped volume,
  two hemispheres, placed by its number on an even scatter (Roberts' R3 sequence), so a neuron
  keeps its place. The senses sit on a disc behind and the actions on a disc in front, and up to
  100,000 of the strongest connections are drawn as lines (4,000 at first, so shapes show). Points glow with
  live activity. Drag to turn it, scroll to zoom; it turns slowly by itself when left alone.
  Sketching every neuron of a 4,096-neuron brain to 100,000 connections takes about 20 ms on
  three cores; the simulation redoes it once a second, or less often if it takes longer.

**The genome view** (Genome in a creature's inspector) lists every gene of the creature: its body
(size, torso, spine and each of the six limb genes, including the ones switched off), its
instincts and upkeep (diet, aggression, libido, appetite, armor, lungs, rhythm), its learning
genes, its voice and its brain. Each gene has a bar for where it sits in its possible range and a
line on what it does to this creature.

**Help** (H, or the toolbar's Help) is a guide to the controls and to how everything works:
bodies, brains, learning, energy, food, water, breeding, fighting, evolution, land, weather,
voices and worlds. Its numbers are the current parameters, so it follows your changes.

**The zoo** (toolbar button, or start with `--zoo`) keeps different creatures from every world
across sessions, in `~/.local/share/evolve/zoo`. Every `zoo_interval` simulated seconds (default
5 minutes), each world, background worlds included, offers it the best of each kind in its gene
pool. A creature at least `zoo_kind_distance` (0.1) from every one there, by the genetic distance
of body and traits that also splits species (at 0.35), joins as a new kind; one closer takes the
place of the most alike only if it scored better. Past `zoo_max_entries` the weaker of the two
most alike goes, so every kind keeps its best. (Until 2026-10-25 each world stored its single
best genome: a zoo of 390 held 10 species, 87% of it in two, and most entries were all but
copies of another.) **Add to zoo** in a creature's inspector
stores (and pins) one by hand. From the Zoo window you can **Drop** copies from the sky into this
world, a background world or every world, or **Place** them where you click. Like every creature
that appears in a world, each copy is a slightly mutated variant (a child of the zoo creature).
Drop 5 or 10 at once if you want them to breed: they're close enough kin to mate. Load another world
and its zoo is still there. A new world starts with `zoo_seed_fraction` (70%) of its population
from the zoo, in pairs of copies of randomly chosen creatures so they can breed, and with the
same genomes in its gene pool. The rest are random. Only creatures scored under today's rules
seed a world (until there are some, it starts all random): those that won under older rules
(free children, limbs that couldn't push) would only bring back what those rules rewarded. You
can still drop any of them by hand. Zoo scores worked out under older rules are marked with a *
and listed after newer ones. When the zoo is full (500), those go
first, then the weaker of the two most alike, so every kind keeps its best; pinned ones never.
- **Pin** and **Delete from the zoo** are beside the selected creature: a pinned one is never
  pruned, and Delete takes one out.
  **Keep N** and **Compact** cut the zoo down to N creatures (10 unless you change it) plus
  every pinned one, after asking: the weaker of the two most alike goes, again and again, so
  what stays is the best of each of the most different kinds, not just the N best scores.
- Pruned, deleted and compacted-away creatures go to `zoo/trash` (the newest 500 are kept
  there), not deleted.
- Only one evolve at a time can change the zoo. A second one (another window, or
  `evolve-headless` with `EVOLVE_ZOO_DIR` pointing at the real zoo) can read it but stores nothing.
- If `index.json` can't be read, it is renamed `index.json.bad-<time>` and the zoo is rebuilt
  from the genome files (scores start at 0, marked *).
- Each row shows a side view of the creature's body.
- Click a row to see it in 3D, spinning slowly; drag the picture to turn it.
- Joints are marked: yellow for hinges, pink for swivels.
- Next to the picture: its body segments, limb segments, joint kinds, brain size, diet and where it
  came from.

The right panel lists the species (clusters of creatures that can interbreed) with their size,
generation, diet, limbs and brain size. Click one to follow its most advanced member.

**History** (in the right panel) draws the world so far: population, progress, traits or generations.
The lines of a chart share one scale, so click a name over it to hide that line, and the scale fits
the others; click it again to bring it back. What's hidden stays so until evolve is closed.

Every parameter is in the left panel and takes effect immediately. They come in groups that open
with a click; the filter finds them by name or description. A parameter off its default has its
name in brass (double-click the name to set it back), its group says how many are, and **Only
changed** lists them all. **Defaults…** sets everything back, after asking. The ones marked ⟳,
under World, shape the terrain and apply when you press **Regenerate terrain** there, which keeps
all the life. **New world**
starts over. **Save / Load** lists the worlds in `~/.local/share/evolve/saves`. A save holds the
complete state, physics included, so a world resumes mid-stride exactly where it was. The world
stops only while it is turned into bytes (a third of a second for a 2.6 GB save of a 5000-a-side
island), each part on its own core; it is compressed (zstd) and written on other threads while
the world runs on. Loading unpacks the parts in parallel too: 2 s for that save.
Closing the window asks first if the world hasn't been saved for over 2 minutes; closing it again
says yes, once the question has been in view for a second and a half. However else the app ends
(the drawing crashes, you log out or shut down, the desktop or the terminal goes, `kill`), the
world is saved first, as `rescued.evo`, `rescued-2.evo` or `rescued-3.evo`, and offered at the next
start. The last three are kept, and they never replace a save of yours. A world started, loaded
or saved less than a minute ago isn't rescued, unless you changed something in it.

**The world also saves itself**, for what no rescue can help: a power cut, `kill -9`, or a log-out,
which gives an app about 5 seconds (a 5000-a-side island, 3.6 GB, takes longer on a busy PC).
- *How often:* whenever a day begins in the world (at midnight; a day is 15 minutes at 1×, see
  `day_length`), and after an hour if the day takes longer. When days go by very fast some are left
  out, to spare the disk: a world isn't saved again within a minute, nor within its size over 6
  megabytes a second (2 minutes for one of 650 MB, 12 for a 5000-a-side island of 4.5 GB; at most
  520 GB in 24 hours). A world that stands still isn't saved again.
- *Where:* to `saves/autosaves/autosave.evo`, in place of the last one, which stays until the new
  one is all on the disk; never over a save of yours. Any world on screen takes the last one's
  place there, so save what you want to keep under a name. Save / Load lists it.
- *What it costs:* the 5000-a-side island stood still for 2 s, and two threads at low priority
  wrote it in 13 to 15 s more (both on two cores of a busy PC). Meanwhile it takes 6.6 GB of memory.
- *After evolve was cut off,* the next start asks whether to go on with the last world: the rescued
  one or the last autosave, whichever is newer. An autosave is first moved among the rescued
  worlds, so that the new ones don't replace it (with three rescued already, the oldest goes).
- *When it can't:* it stops, and says why, rather than leave the disk with less than 20 GB free or
  take more memory than there is. Of two evolves running, only the first saves by itself.
- Settings has the switch. `EVOLVE_AUTOSAVE_EVERY=120` saves every 120 s, to try it out.

**While you were away.** Come back to the window after half an hour or more, with at least 5
minutes gone by in the world, and a card says what became of it: how many are alive and how few or
many there were at worst and best, who was born and what they died of, species that rose, came or
died out, records well beaten, and settings somebody else changed (an assistant, say). A line is a
way in: click it for the creature, or for its graph in Reports. While the window is being recorded
it waits. `EVOLVE_AWAY=190` shows it at the start, as if you had left 190 minutes ago.

## How it works

**Genome.** The body is a torso (the head end, with eyes and mouth) followed by a spine of 0 to
5 more segments, so a creature can be one block, a caterpillar or a snake. The spine gene sets the
segments' size and taper, which way they bend (side to side or up and down), their range and
strength, and whether the joints are hinges or swivels. Six limb genes follow. Each can be switched
on or off. Each grows from any body segment, or from the tip of an earlier limb. Each has 1 to 3
segments (thigh, shin, foot; upper arm, forearm, hand), with tapering size and a resting bend at
the knees. A gene also sets the limb's direction, hinge axis, range of motion, motor strength, and
whether its tip is a flat paddle. A limb can be *mirrored* to make a symmetric pair, and limbs
hanging off a mirrored limb are mirrored with it. A body is capped at 24 parts. Traits cover body
size, diet (plants or meat), built-in leanings toward eating, mating and attacking, armor, lung
capacity, the frequency of an internal rhythm, and how fast the brain learns. Lineages have their
own color hue, which drifts slowly.

**Joints.** A creature's body is one articulation (a rapier multibody): its joints are solved in
joint coordinates, so they can't drift apart, and a limb pushing on the ground has to lift the
body's real weight. Every joint has a genetic range of motion that the physics enforces.
- *Hinges* bend about one axis. They are the cheap kind. A limb's knees bend mostly one way (a
  quarter of the range the other way), like real knees and elbows.
- *Swivels* bend about two axes, with twisting along the bone locked: a hip or shoulder, or, all
  the way down a limb, a tentacle. Each is two hinges in series through a small knuckle (a
  universal joint). They're more flexible, but each unit of work costs `swivel_energy_cost` (2x)
  what a hinge's does.
- *Why a multibody:* until 2026-10-22 joints were separate constraints, and rapier's solver
  pumped energy into any body with many joints on one part (six legs on a torso was enough):
  bodies flung themselves about even with their muscles off. The best creatures in the zoo had
  evolved to ride it, bouncing over the ground off the ground three-quarters of the time. Now
  they barely move until evolution finds them a real gait. The physics costs about twice as
  much (about 3 ms a step for 50 creatures: one substep of 8 passes).
- *Limbs in the ground:* a fast limb could pass into the ground between steps and stay there.
  In 3% of lives a part sank half a meter or more, which looked like creatures falling through
  the ground. Each part now looks ahead as far as it will move in the next step, up to
  `soft_ccd` (0.5 m; rapier's soft continuous collision detection), which cut that to
  0.15–0.3% at no measurable cost (2026-10-25, the `sinking` diagnostic).
- *The ground creatures collide with:* on a terrain finer than `ground_collision_cell` (0.3 m),
  the physics ground samples every few grid points (the drawn ground keeps them all), in pieces
  of 128 samples a side. A body part on ground sampled every 0.16 m (an 800 m island at 5000 a
  side) has many more triangles under it to collide with, for detail no body can feel: sampled
  every 0.64 m, physics took 46% less time (every 0.32 m, 35% less), and the pieces in each
  physics world went from 1600 to 100 (each is a collider its broad phase keeps). The
  price is that the two grounds part a little: every 0.32 m, typically 2 mm under creatures, 6 cm
  at the 99th percentile and 11–14 cm at worst; every 0.64 m, up to 20–30 cm on steep stream
  banks and dug holes, enough to see creatures sunk into a bank, so the default is 0.3 m (set 0.6
  for the extra speed). Bodies buried by a reshaped
  ground are rescued to the physics ground (`Terrain::collision_height_at`), not the drawn one.
  The default 177-a-side world (1.25 m apart) is unchanged; 0 samples every point.

**Physics on many cores.** Rapier solves a world's articulations on one thread, so the world's
physics is split into `physics_shards` (12) physics worlds stepped in parallel, each on a thread
of its own. Every tenth of a second, creatures and obstacles are regrouped: anything whose parts'
bounding boxes come within 0.6 m of each other shares a world (so creatures that touch collide,
fight and mate as before), groups stay where most of their members are, and whole groups move out
of busy worlds to even the load. A creature moves between worlds exactly as it is (pose, joint
angles, motors, every velocity). Eyes see into every world. With 790 creatures this runs about
4x faster than one world (71 steps a second on a Core Ultra 9 285K, about 1.2x real time).
Background worlds run at `background_population` (a quarter) of this world's population and at a
lower CPU priority, so they use spare cores without starving this one. This world gets 12
threads, or more when fewer background worlds leave cores spare (a tenth of the machine is kept
free): with them off, a fixed 12 left half of 24 cores idle, and raising `physics_shards` past
12 gained nothing, the extra physics worlds waiting for a thread.
- *The rest of a step on many cores too:* senses, muscles, forces (water, wind, whirlwinds) and
  the checks after physics (speed caps, breath, impacts) run each physics world's creatures on
  its own thread; eating, trampling and fighting work out what each creature does in parallel
  and then apply it in creature order. A world comes out the same on one thread or many (a test
  checks it to the bit). On a 400 m world with 500 creatures this cut those phases from about
  3.2 to 1.3 ms a step (2026-10-25). The Performance panel and the MCP world report (its Step:
  line) time every phase of a step.
- *Speed:* the angle a joint aims for moves at most `max_joint_speed` (8 rad/s for a half-meter
  segment; longer segments slower, shorter ones faster, like pendulums). The brain can change its
  mind 30 times a second, but a limb swings rather than snapping back and forth in a blur.

Every joint axis has its own fixed brain channel tied to its gene, so growing a knee on one leg
never rewires another.

**Brain.** A recurrent network: every hidden neuron feeds back into every other one each tick,
so the brain keeps a state between ticks (memory, rhythms, plans). Weights are stored as f16.
Creatures made from scratch start with `brain_min_neurons` (64). Brains then grow or shrink
through mutation, by about 20% at a time (`brain_resize_rate`, with a slight upward bias set by
`brain_growth`), up to `brain_max_neurons` (4096; the slider goes to 8192). Crossover lines
parents up neuron by neuron. A brain costs `brain_energy_cost` per million connections per
second. Connections grow with the square of the neuron count: a 2048-neuron brain has 4.3 million
of them and costs about as much as resting metabolism, so a big brain has to pay for itself.
On 2026-10-22 every brain was doubled. Genomes from before that (in the zoo, the gene pool or an
older save) double their neurons once as they come into a world; the new neurons are wired in
weakly, so what the brain already does carries over.
- *Senses (135):*
  - the rhythm, energy, health, oxygen, thirst and age;
  - a mating drive: an urge that builds while the creature is mature, past its cooldown and fed
    enough to breed (over `mate_drive_time`, faster with a high libido gene), fades when it goes
    hungry, and resets after mating;
  - hearing: the direction and loudness of the loudest call it can hear, its pitch, and how much
    the caller's voice is like its own;
  - how much earth it's carrying;
  - posture and speed;
  - the direction and closeness of the nearest plant, meat, open water and creature;
  - how related that creature is, its size and aggression;
  - the direction of the nearest potential mate (mature and close enough genetically);
  - the direction and closeness of the nearest loose stone it could lift, and whether it holds
    something in its mouth;
  - the direction and closeness of the nearest totem of fear in reach;
  - three obstacle rays, pain, how submerged it is, and three memory values;
  - every joint angle (82 channels, most of them unused by any one body).
- *Actions (94):* a target angle for every joint axis (82 channels), eat, attack, mate, call
  (and its pitch), dig, pile, grip, throw, and memory.
- *Voices:* every creature has a voice of its own, set by four genes: natural pitch, timbre (how
  inharmonic and bright), rasp and warble. Kin sound alike.
  - *Calling:* a creature calls when its brain says so, louder or softer and pitched up or down.
    A full call carries `call_range` (40 m) and costs `call_cost` energy.
  - *Hearing:* creatures hear the call that sounds loudest from where they are.
  - *Meaning:* what calls come to mean (a mating call, a warning, nothing) is up to evolution.
  - *Old creatures:* upgraded from older versions they start silent, with a voice of their own
    worked out from their genome.
- *Lifetime learning:* creatures learn while they live, by trial and reward (reward-modulated
  node perturbation with eligibility traces):
  - *Trying things:* each joint's movement wanders a little around what the brain asks for (the
    `explore` gene, scaled by `exploration`).
  - *Remembering what was tried:* each output connection keeps a fading trace of the recent
    variations and the brain activity behind them (the `trace_time` gene: how many seconds back
    a reward can reach).
  - *Learning from surprise:* when things go better than the creature's running average, the
    traced variations are written into a learned layer on top of the inherited output weights;
    when worse, the opposite.
  - *What feels good:* eating, mating and drinking in proportion to need; getting closer to food
    when hungry or water when thirsty (weighted by the `seek` gene). Pain feels bad.
  - *How long it lasts:* lessons fade back toward the inherited wiring over `learned_memory`
    (half-life 5 minutes). The `plasticity` gene sets how fast each creature learns, and
    `learning_rate` scales everyone.
- *Inheriting lessons:* when a creature breeds, `learned_inheritance` (half, by default) of what
  it has learned is written into the genes it passes on. The same goes for a life good enough
  for the gene pool, so creatures that fall from the sky inherit too. Lineages can build on what
  their ancestors figured out, while evolution still decides how much each one explores, how
  far back it remembers, and what it finds rewarding.

**Energy and water.**
- *Energy* comes only from eating: plants, or meat in proportion to the diet gene.
  - *What it costs:* it drains with body mass (mass^0.75), brain size, armor, lung capacity,
    calling, and the mechanical work the joint motors do (double for swivels): each motor's
    torque (what it takes to swing the limb beyond it as asked, up to the motor's strength)
    times how fast the joint turns. (Rapier doesn't report a multibody's motor impulses.)
  - *Motor work:* until 2026-10-22 a bug meant motor work cost nothing, so flailing was free and
    tentacles were no dearer than hinges. Now ordinary movement costs little and a creature
    thrashing at 80 W per kg pays about twice its resting metabolism.
  - *Starving:* a creature with no energy starves.
- *Strength:* each joint's motor is a servo. It holds the angle the brain asks for against any
  load up to its strength, `motor_torque_per_kg` (6) N·m per kg of body times the limb's strength
  gene, and pushes with all of it once the joint is forced `motor_reach` (0.2 rad) off target.
  It's damped at twice critical for the limb it swings (`motor_damping_ratio`): at once critical,
  some bodies with several swivels in a row shook themselves apart (a limb at 1,700 m/s).
  - *Why servos:* until 2026-10-23 the motors were rapier's default kind, whose spring scales with
    the inertia of the limb it swings. A light leg planted on the ground could push with only a
    sliver of its strength, however strong, so creatures flapped their limbs without moving
    themselves, and raising the strength did nothing (doubling it on 2026-10-22 changed nothing:
    the limit was never reached). With servos, random creatures move their bodies 2.4 times as
    fast (median 0.24 m/s against 0.10), with no faster limb tips (no flinging).
- *Breath:* muscles burn oxygen in proportion to their power per kg (`exertion_oxygen`), and a
  creature breathes it back in while its head is above water (`breath_rate`, scaled by the lung
  gene). Hard work can outpace breathing. Below 30% breath its muscles weaken, so a sprinter must
  pace itself. Underwater it holds its breath (`breath_time`), and drowns when that runs out.
  Pushing for real costs real oxygen: with servos, random creatures (which flail as hard as they
  can) were out of breath 58% of the time, so `exertion_oxygen` went from 0.006 to 0.004 (47%).
  Evolved creatures pace themselves; before servos one evolved world was short of breath 6% of
  the time.
- *Thirst:* a full creature runs dry in `thirst_time` (6 simulated minutes) and then loses health.
  Putting its mouth in water refills it in about two seconds, and rain helps a little. Any water
  will do.
- *Health* drops from bites, from drowning (holding breath underwater too long) and from thirst,
  and regenerates slowly.

**Breeding.** A mature, willing creature with enough energy that is near a genetically close
(`species_threshold`), willing partner produces a child. The partner only needs half the energy
bar. The genomes cross over, then mutate. The parents pay for the child's body, at the meat it
will be worth when it dies (`meat_per_mass` per kg, split between them), then each gives it part
of what it has left as its energy. Pairs that can't pay for the body and still give the child a
quarter of what its body can store (`child_start_fraction`, and never less than
`min_child_energy`) don't breed, and neither does a creature that hasn't yet eaten
`breeding_food` (50) in its life, so births come from foraging rather than from the 80 energy a
creature falls from the sky with. In new worlds only food eaten away from where it was born
counts (`breeding_food_away`; see "Doing without the sky"). (Until 2026-10-24 a body cost 0.8 per kg and the only floor was
5: a 120 kg pair at the mating threshold could give its child about 7, and every child born in the
census starved within 40 s without eating.) Without the body's cost, crowds of meat-eaters once lived on their own
dead: every birth was a free body and every death left meat, so they gathered in heaps and bred
without ever leaving. Genetic distance splits the population into species that can't
interbreed. Breeding alone (`asexual`) is on in new worlds.

**Combat.** A creature that touches another with its torso (its head; the eyes show which end)
and wants to attack bites it. Damage depends on the size ratio and the target's armor. Biting
costs energy and has a cooldown, and the target can bite back. The dead leave meat where their
body parts were, and the meat rots over time. A creature that fell from the sky cost nothing, so
it leaves meat only if something killed it, and then more of it (`sky_meat_per_mass`, 1 per kg,
against `meat_per_mass`, 0.25 in new worlds, for a body born here, which can't leave more than its parents paid):
hunting it pays, but one that starved, drowned or died of age leaves nothing. (When every such body left meat, the population floor rained free
carcasses, and huge limbless carrion-eaters that never moved took over.)

**Rain and the gene pool.** Creatures fall from the sky to bring the population up to
`min_population`: as fast as creatures die (net of births, over the last 10 s or so), plus the
gaps up to the minimum and up to `max_population` divided by `rain_fill_time` (10 minutes in a new world). Past the
minimum the rain eases off, smoothly at both ends, and it stops at the maximum, so the population
settles between the two. (Until 2026-10-25 it rained at most four a second, only below the
minimum: creatures lived about 50 s, so the population settled near 200 against a minimum of
790.) A minimum of 0 turns the rain off. They come from three sources in proportion to three weights: bred from this world's hall of
fame of the most successful genomes seen recently (`rain_from_world`, 0.5), mutated copies of
zoo creatures, so kinds that died out here come back (`rain_from_zoo`, 0.2; each world keeps 16
to hand, taken again whenever the zoo changes), and random (`rain_from_random`, 0.3). The
settings panel shows the share each gets.

A life is scored by what it achieved, in "plants' worth":
- *Eating:* 1 per plant's worth of food or meat eaten at least `score_food_away` (4 m) from
  where it fell or was born.
- *Hunting:* `score_kill` per kill made that far away too: 0 by default, so hunting pays through
  the meat it brings (see "What tuning taught").
- *Breeding:* 0.5 per child, plus 1 per plant's worth of energy given to children.
- *Travelling:* 1 per 50 m of net progress, and 1 per `score_approach` (3) m closed on food while
  it has room to eat.

In new worlds food and travel count per body size (`score_size_exponent`,
`score_travel_size_exponent`), and the whole score counts half as much again for each birth in a row
since an ancestor fell from the sky, up to five (`score_line`).

Lasting long earns nothing by itself. Children must start with at least `min_child_energy`.
Before both rules, tiny limbless specks that bred where they landed topped the rankings: their
energy store was so small that one bite made them "well fed" enough to breed, and every child
scored 4 points. The inspector shows a creature's score and its breakdown. The director and the
species panel spotlight the best scorer.
Distance counts net progress over 5-second windows, because an earlier per-second tally ended
up rewarding creatures that just flailed in place. This keeps
evolution moving until the population can sustain itself.

Closing in on food was added on 2026-10-24, when a 217-day world had bred 350–450 kg flailers.
They fell from the sky with 80 energy, burned about 2 a second (a third of it on muscles that
moved them 13 m a minute) and starved within 40 s, with 1,100–1,600 plants standing and one 2–5 m
away from three quarters of them; a third never ate at all. Scored on food alone, the pool
rewarded landing beside a plant rather than walking to one. The gene pool now only crosses two
genomes close enough to interbreed (else it copies one): the pool holds lineages from every world.

**Seeing what a world is doing.** Every 10 simulated minutes each world writes a line to the
terminal (the journal, when the app runs as a service): population and how many were born there,
births and arrivals from the sky per minute, deaths, age at death, food eaten and distance
covered per creature-minute, the longest unbroken line of births, body and brain size. The full
report, from the MCP server below or the `census` diagnostic test, adds deaths by cause and by
origin (random, gene-pool copy, gene-pool cross, zoo, born), where energy went (basal, brain,
muscle, healing, digging, calls and attacks), muscle energy per 100 kg per 100 m travelled, how
far the starved were from the nearest plant, what the scores of the lives let into the gene
pool were made of (food, kills, children or travel), and the best creatures alive.

The world on screen also says there what holds it up: each pause over 120 ms with what it was spent
on (six a minute at most, the rest are counted), and every 10 minutes one line on how the time
went and one on memory: what brains, the ground and the rest take. `EVOLVE_JOURNAL_SECONDS=60` has
those two lines every minute. `evolve-headless` ends with the world's fingerprint (`# world`), the
same to the bit for the same save, build and time, and with how the loose ground stands
(`# ground`).

**MCP server.** The app (and `evolve-headless --islands N --mcp PORT`) serves the
[Model Context Protocol](https://modelcontextprotocol.io) on `http://127.0.0.1:7311/mcp`
(`--mcp-port N` to move it, 0 to turn it off), so an AI assistant can look into the running
world: `worlds_summary`, `world_report`, `list_creatures`, `creature`, `watch_creature` (follows
one for some simulated seconds and describes its gait: travel, heading, how upright, which limb
tips touch the ground and how often they step, whether it closes on food), `get_params`,
`set_param`, `save_world` (to a new `.evo` file) and, in the app, `screenshot` (the view turns to
a creature for a moment and back). It listens on localhost only and turns away requests from web
pages. Register it with Claude Code:

```
claude mcp add --transport http evolve http://127.0.0.1:7311/mcp
```

A watch on a paused world waits until the world runs again.

**Experiments.** `start_experiment` tries other settings in background worlds: each arm (a name
and the settings it changes) runs beside a *control* arm on the world on screen's settings,
`replicates` times each (default 2) on as many islands, every arm of a replicate on the same
island from the same start. Each arm's gene pool starts as the world on screen's; arms trade
genomes with no world and put none in the zoo, so what they breed is down to their settings. They
all run at one pace (`speed`, default 1x real time) so they keep step. They are background-sized
(`background_population`) on ground no finer than the water grid, so an arm is judged against the
control, not against the world on screen. Arms pay a brain price of their own, steered into the
GPU time the world on screen and its islands leave, so running an experiment doesn't make brains
dearer on screen (sharing one price, six arms at 3x made them 15 times dearer, and the world on
screen's brains shrank to a quarter). `experiment_report` puts each arm's one-line summary
side by side (`world_report` on an arm's world has the detail), `stop_experiment` ends it, and a
new or loaded world ends it too. The Worlds panel names the arms. An arm's brain price is steered
on the brain memory its living brains use, not the memory held: buffers never shrink, and when
it was the memory held, an arm that once overfilled its share held every arm's price at the top
for good, so their brains shrank to a tenth of the world on screen's.

**Stats record.** The app keeps how every world does over time (the world on screen, islands and
experiment arms) in a SQLite database, `stats.sqlite` next to the saves directory
(`~/.local/share/evolve/` by default; `EVOLVE_STATS_DB=FILE` puts it elsewhere). Every 5
simulated minutes each world adds a sample: for each kind of creature (all, fell from the sky,
born, bred from the gene pool, copies, crosses, random, zoo, retests) the sums over the lives
that ended (deaths, minutes lived, meters travelled, muscle energy, food, children, kills, causes
of death, median and p90 age) and how many arrived (births, sky spawns by source); and for the
world, births and sky spawns, the living, plants and how much of the land has one within 5 or 10 m, median body and brain size, brain price and the
gene pool's score. Rates are worked out when read, so short windows add up exactly into longer
ones. Settings changes (a slider's drag counts once), loads, new worlds and experiments are kept
as events. A world keeps its id in its saves, so its history carries on across restarts. The
**Reports** button opens the graphs: pick a world, metrics (travel, muscle cost per meter,
lifespan, births and sky spawns per minute, sky share of arrivals, food, children, body mass,
deaths by cause...), kinds of creature, how far back and how coarse, against the clock or the
world's own time (clock times are marked at round hours and midnights, and each graph's lines are
named above it); changes and events are marked on every graph and listed below them. The MCP
tool `stats_history` reads the same record. Headless runs and tests don't record.

**World.**
- *Terrain:* an island in an ocean. The coast follows the hills, with headlands and bays
  (`island_size`, `coast_roughness`). The terrain is a noise heightfield that is also the physics
  collider, with water at an adjustable level. Plants grow best just above the shoreline and
  die when flooded. Beside a stream, pond or lake they grow faster (`water_growth`: half again as
  fast at the water's edge, less with distance, no faster 5 m away), grass and trees alike.
- *Plants:* two kinds. Grass stays small and soft, seeds nearby, and fills open ground. Trees
  start as soft seedlings that grazing can stop. A seedling that grows full uneaten, clear of
  other trees, turns woody and grows over about an hour (`tree_growth_time`) into a tree 8–12 m
  tall (`tree_height`).
  - *Trunks* are solid from 2 m up, in every physics world like the ground: creatures and stones
    bump into them, and eyes see them.
  - *Wood* is hard to eat: gnawing gives a tenth of a bite (`wood_bite`), and a grown tree holds
    2,000 energy of it (`tree_wood`).
  - *Fruit* grows on trees past half their height (`fruit_rate`, `fruit_energy`). It hangs in the
    crown, where only a mouth that reaches it can eat it, falls after three minutes
    (`fruit_hang_time`), and rots on the ground over five (`fruit_rot_time`), sometimes sprouting
    a seedling where it lay (`fruit_sprout`). Most fruit is eaten off the ground; tall bodies
    can reach the low crowns of young trees.
  - *Knocking food about:* a body part moving faster than 0.8 m/s through fallen fruit or meat
    sends it its way at `knock_strength` (0.7) of its speed; it slides, slows and comes to rest
    (ground gentler than about 25° holds it). A trunk struck faster than `shake_speed` (1.5 m/s)
    drops some of the tree's hanging fruit, a tenth at that speed and most of it at three times
    it, once a second at most. So kicking food closer and shaking trees are there for evolution
    to find.
  - *Seeds* ride the wind for as long as they take to fall from the crown (`seed_fall_speed`):
    about 15 m from a 10 m tree in a breeze, across the island in a storm.
  - *Old trees* die after about four hours (`tree_lifespan`) and fall, dropping their fruit.
  - The plant sense points at the nearest food a creature could eat (grass, seedlings, fallen
    fruit, fruit within reach), never at wood. Saves from before trees load with their plants as
    grass, and get a forest of mixed ages planted the first time they load.
- *Day and weather:* the sun rises and sets over `day_length` (15 simulated minutes; nights take
  about a third of it). Clouds, rain and storms come and go on their own (`weather_period`,
  `storminess`).
  - Rain makes plants grow faster and gives a little water.
  - Wind pushes on creatures with real air drag, up to about 20 m/s in a storm.
  - The weather is a function of the world's clock and seed, so a saved world keeps its sky.

**Earthworks.** Creatures can reshape the island.
- *Digging and piling:* a creature digs earth out at its mouth when its brain's dig output is
  up, carries it (up to `soil_per_kg` of its body mass), and piles it back wherever its pile
  output says.
- *Limits:* earth is conserved and moving it costs energy (`dig_cost` per m³). Ground can be dug
  `dig_depth` (1.5 m) below and piled `pile_height` (1.5 m) above where the world made it.
- *Slumping and weathering:* loose earth can't stand steeper than `slump_angle` (35°): it slides
  down until it holds, so holes become bowls and heaps become mounds, and the land stays
  walkable. Ground left alone for `earth_rest` (10 minutes without being dug, piled or raised, in
  blocks of 16 grid points a side; earth sliding on its own doesn't count) weathers back toward the land as it was made, halfway in
  `earth_recovery` (2 hours); disturbing it starts the wait over. Slopes settle twice a simulated
  second in blocks of 64 grid points a side, only those where something changed or still slides, and
  on a big world 64 more in turn, so all of a 5000-a-side island is looked over in under a minute.
  (Until 2026-12-25 one box was swept around everything that slid. On that island it grew to 10
  million points and took 55 ms each time; now it's 13, and five simulated minutes on (one run) a tenth as many slopes were left too steep.
  The same save goes on a little differently than in builds from before.)
- *What it can build:* pits, ponds where a hole goes below sea level, mounds, walls, ramps and
  dams. There are no tunnels or overhangs: the ground stays a smooth surface, reshaped in place.
- *What follows:* the physics ground, plants, water and rendering follow the new shape. Freshly
  moved earth shows as bare soil.
- *Senses:* the brain feels how full its load is.
- *Starting out:* random creatures start with digging off and upgraded ones with it silent, so
  evolution has to find it worth the effort.

**Carrying and building.** Creatures can also pick things up in their mouths and move them: the
makings of walls, piles, caches and gardens, if evolution finds a use for them.
- *Grip:* with its grip output above 0.2 and nothing held, a creature picks up the nearest thing
  within reach of its mouth (`eat_reach` + 0.25 m): a loose stone or boulder it can lift (up to
  80% of its own mass), a plant, or a piece of meat. Below 0 it lets go, setting the thing down at
  its mouth. A stone is carried at the mouth and passes through things while carried; its weight
  pulls down on the torso, so carrying is work.
- *Throw:* with its throw output above 0.5 it lets go with a toss forward, up to 8 m/s (up and
  away), stones and food alike.
- *What lands where:* a stone or boulder falls and lies where it's dropped, so stones set down on
  stones make piles and walls; a plant takes root again where it lands (on land), so plants can
  be moved and gardens made; meat lies where it's dropped.
- *Senses:* the direction and closeness of the nearest stone it could lift, and whether it's
  holding something.
- *Stones:* `stones` (150) loose stones, 3 to 25 kg, lie about each new world in patches. The
  Stones tool scatters more.
- *Starting out:* grip and throw start switched off (in random creatures and in upgraded brains
  alike), so carrying, like digging, has to be found worth the effort. When a creature dies, what
  it held drops where it was. The inspector shows what a creature holds.

**Land and water** (`hydrology`, hydro.rs). Rain runs off the island and the island wears.
- *Streams:* every couple of simulated seconds the island is drained toward the sea. Each point
  passes its water to a downhill neighbour, and water in a hollow fills it and spills over its
  lowest edge. Where enough water gathers from uphill, a stream runs (`runoff` sets how big).
  Streams swell in rain and dwindle over the next half hour or so as the ground dries.
- *Lakes and ponds:* rain collects in hollows, including holes creatures dig. All the rain on
  everything draining into a hollow gathers there (`rain_rate`, 40 mm an hour at full strength,
  several times real rain so lakes fill within a session), and the water lies level. A full hollow
  spills over its lowest edge, downhill into the next hollow or the sea. Lakes lose water slowly to
  evaporation and seepage (`evaporation`, 8 mm an hour), so they last through dry spells and
  shrink in long ones. Water is conserved: when creatures dig or pile earth in a pond, or a hollow
  is worn away, the water moves on rather than vanishing.
- *In the water:* lakes, ponds and streams are water like the sea: creatures float, swim, hold
  their breath and can drown in them, and drink from them; the water sense finds them.
- *Erosion:* streams slowly cut their beds deeper, faster with more water behind them, on steeper
  ground, and on trampled ground (`erosion_rate`). The cut can go `erosion_max_depth` (2.5 m) below
  the original land, but never steeper below its banks than `slump_angle`, so water wears valleys
  rather than slots. A long wet spell carves gullies down the hillsides; dry spells don't.
- *Trampling:* feet wear the ground they move over, more for heavier and faster creatures
  (`trampling`). Busy ground turns to bare earth, then to slick mud with puddles when wet. Plants
  grow poorly on it, and nothing grows in a stream. Left alone, worn ground grows back, halfway in
  `wear_recovery` (60) minutes.
- *Looks:* soaked soil stays dark after rain. Streams are drawn from how the water runs, not from
  its depths (streams.rs, streams.wgsl): curves from point to point of the drainage network, as wide
  as what runs in them, over a bed of gravel and between worn banks, wherever water gathers in a
  valley. A stream deeper than about 15 cm has a surface of its own to float in, lying level from
  bank to bank. (Until 2026-12-25 they were drawn from the depths of the 1 m water grid: all two
  cells wide and cut off along its lines, like slabs of glass on the hillside.) To the creatures a
  stream still counts as about 2 m wide, however thin it looks: that far they can drink from it, and
  plants drown. Lakes and ponds lie level, clear at the edge, and end where the ground rises over
  them. Only water that joins the sea has the sea's swell, surf and wet sand; closed ponds are calm,
  and a bay behind a narrow neck nearly so. The shaders read the soil's wetness and the ponds'
  depths from a buffer and interpolate them smoothly between grid points (bicubic) for every pixel.
  Flecks of foam (up to 3,000, near what the camera looks at) ride down the streams' curves, faster
  where they're steeper (`flowing water` in Graphics turns them off). Each is a lacy patch of foam,
  one of nine made from noise with soft edges, of its own size, stretch, angle to the flow and
  faintness.
- *Drawing a big terrain:* the ground is drawn as squares of 128 by 128 cells. On terrains of more
  than 513 points a side, a square farther from the camera is drawn with every 2nd, 4th, 8th or
  16th point, and a skirt hanging from its edges hides the cracks against a neighbour drawn at
  another level. Close up it is always the physics surface, point for point and triangle for
  triangle. When the ground changes, only the squares that changed are rebuilt, and only the rows
  of water that changed are sent to the GPU; on a big terrain the comparison runs on a thread of
  its own. At 5,000 points a side (25 million) that's about 410,000 vertices drawn from 40 m over
  the middle, against 25 million for the whole grid. `tint terrain detail levels` in Graphics
  shows the levels.
- *Cost:* about 1.6 ms of one core every 2 simulated seconds per world.

**Swimming.** Water gives buoyancy and costs breath. Drag acts at two points along every body
part, so a limb sweeping about its joint feels more push at its fast end. Drag has a linear part
and a pressure part that grows with the square of speed (`swim_drag`). A fast stroke therefore
pushes much harder than a slow recovery, which is what lets paddles, flippers and wriggling bodies
swim. Drag is stronger across a part than along it, so a flat paddle swept face-first works like
an oar.

**Older saves and zoo creatures.**
- Saves from before multibody joints (EVOLVE04) and before multi-jointed bodies (EVOLVE03), and
  zoo genomes from before multi-jointed bodies, still load. So do gzipped saves from before saves
  were written in parallel (EVOLVE06).
- Their brains are rewired onto the new layout so they behave exactly as before. A test checks
  this.
- Creatures in an old save are rebuilt from their genomes where they stood.

## Hardware: CPU, GPU, NPU

At **Max** speed the program is built to keep the whole machine busy.

To share the machine instead, use **low priority** (the **Settings** window: never, when the
window is minimized, which is the default, or always). Once a second it looks at what other
programs use (CPU from `/proc`, GPU time and memory from `nvidia-smi`). When less than a set share
of the CPU or GPU is free (10% by default) and other programs take part of it, every world slows
down, to a set slowest pace at the least (5% by default); with 15 points more free it speeds up
again over about 20 s. The window draws fewer frames to match, and about one a second while
minimized. When other programs leave less than a set amount of GPU memory free (1 GB by default),
brains move to the CPU (what they learned goes with them, and they think the same there, only
slower) and the GPU memory is handed back; they return after 30 s of room. Only the pace changes,
never the world: the brain price that steers toward `gpu_target` holds still while slowed down.
On a 24-core machine with an RTX 5080, a path-traced render taking the whole GPU brought the world
to 5% within 5 s, and it was back to full pace about 25 s after the render ended. Minimized is
known on X11 (and Windows and macOS), not under native Wayland.

The Settings window holds what belongs to the computer rather than to a world (low priority, the
size of text and panels, from 90% to 200% as far as the window has room, and the graphics
toggles), kept in `~/.config/evolve/settings.json`; a world's own parameters are in
the panel on the left and saved with it.

The **Computer** button (or *Graphs over time* under Performance, folded at first, in the right panel) graphs, over the last 2 minutes to 2 hours, how much of the CPU, the GPU, RAM
and GPU memory evolve uses against other programs (stacked: evolve in blue, everything else in
orange on top), with the world's speed and low priority's pace below. It's read every second or two
from `/proc` and `nvidia-smi` while the app runs (the GPU's part every 10 s, unless this window is
open or low priority is on: each look starts `nvidia-smi` three times); the MCP tool `machine_load` gives the same as CSV.

- **GPU, brains:** every creature's brain runs on the GPU (`gpu.rs`, `brain.wgsl`). All brains of
  a world are evaluated in two batched compute dispatches per brain tick: one for every hidden
  neuron of every creature, one for every output plus the learning step. Results are read
  back one tick later, so the GPU thinks while the CPU runs physics. Brains live in growable GPU
  buffers, and `gpu_memory_gb` (default 8) caps their total memory across all worlds, shared in
  proportion to their populations; a brain that doesn't fit is trimmed. The kernels match the CPU reference (`brain::step_cpu`) to within
  5×10⁻⁶. 50 brains of 2048 neurons take 0.52 ms per tick, about 830 GB/s, close to the RTX
  5080's memory bandwidth. Without a GPU, or with `EVOLVE_CPU_BRAINS=1`, brains run on the CPU.
  If the GPU is lost while a world runs (its driver crashes or restarts, or it hangs for a minute),
  the brains go on on the CPU and the log says so. Every other brain tick one creature's learned
  weights are copied back, in turns, so each loses what it learned since its turn: about the last
  20 s with 300 creatures.
- **GPU, drawing:** Bevy on wgpu/Vulkan, in HDR with bloom and filmic tonemapping, with custom
  shaders in `crates/evolve/src/shaders`:
  - *Sky:* a sky dome with sunrise and sunset colors, a sun and moon, stars, and clouds with some
    height to them, bright on top, that drift with the wind and darken in storms. Dawn and dusk
    glow toward the sun and light the land, and the moon has a halo.
  - *Ocean:* Gerstner waves that grow with the wind, depth-tinted from turquoise shallows to deep
    blue, reaching the horizon. Crests break into whitecaps that are carried along and left behind
    as thinning lace. Waves break again on the way in to the beach, run up the sand and draw back,
    leaving froth and a wet shine (placed by the water's depth over the slope of its bed). Rain
    makes rings on the water, and a low sun leaves a glittering path. Where land runs off the edge of the map, its cut side shows turf, soil with
    roots and stones, and beds of rock (cut.rs).
  - *Splashes:* creatures moving through the sea leave spreading rings; hitting the water fast
    throws spray and white water, and parts bursting out drip (splash.rs).
  - *Land:* patchy meadows, layered rock, rippled and wet sand, and cloud shadows. Near the camera
    (out to 36 m) blades of grass stand on it, swaying in the wind; "Grass" under Graphics in the
    Settings window turns them off, and ray-traced lighting goes without. They're only for looks:
    what creatures eat are the plants. Trees, bushes, stones, creatures and bodies each darken the
    ground close under them (shade.rs), so they stand on it rather than float.
  - *Creatures:* rounded bodies, drawn within their physics shapes, with pale bellies and markings
    of their own: hunters are striped and grazers spotted, and relatives are marked alike (fainter
    when creatures are colored by a number). Their eyes look where they're going, blink, and droop
    when they're worn out; their jaws open to eat, bite and call, and show teeth if they hunt. A
    hard landing presses a body together and raises dust from dry ground. The dead go limp, grey and
    sink away. Wounds show, and skin shines when wet. A glow along the edges tells their state, pulsing
    for mating and drowning. A thin rim shows the selected one. (Ray-traced, they go without
    markings.)
  - *Meat:* haunches, rib cages and steaks.
  - *Plants:* grass as low flowering bushes and tufts, and trees at their real size (conifers, broadleaves and
    poplars) that sway in the wind and topple when they die, with fruit in their crowns and on the
    ground. Close up they have single leaves, fronds and petals; farther off, simpler shapes. Where
    the ground has worn away under a tree it's drawn standing on the ground, so it can appear some
    meters below where the physics has it.
  - *Weather:* rain that falls at every depth of the view, haze that hides the distance, and
    lightning that also flashes inside the clouds.
  - *Light:* the sun and moon light the scene, with shadows that scale with the camera's distance
    and move on in small steps, and the sky fills them in from above.

  The weather and time of day come from the world, smoothed so they don't flicker at Max speed.
  `--time-of-day F` and `--weather clear|cloudy|rain|storm` override what's shown, for
  screenshots. A frame takes 1 to 2 ms of GPU time at 1600×831 on an RTX 5080, so the
  frame rate is just the monitor's refresh rate and the GPU stays free for brains.

  The world reaches the screen as snapshots, drawn a little in the past at an even pace
  (playback.rs), so creatures move evenly when the simulation doesn't. A 5000-a-side world gives
  the screen a new copy of its ground once a second: 100 MB for the heights alone. Threads of
  their own find what changed in it, pack it and build the meshes, and the graphics card gets it
  a few MB a frame (upload.rs). Done in the frame, as until 2026-12-24, it was a jerk of 0.1 to
  0.2 s every second. The log (standard error) has a line on every frame over 100 ms with what took
  the time, one on the slowest frame of the start, and one every 10 minutes on how smooth the frames
  were. A window nobody sees draws
  about once a second, and says so there. The simulation then tells it how things stand twice a
  second, and gives it the ground every 10 s.
- **CPU:** one world's physics stops getting faster at about 8 threads (rapier: 4.3 ms per step
  on 1 thread, 1.2 ms on 8, still 1.2 ms on 24). So the rest of the cores run **background worlds**
  (`parallel_worlds`, default about one per 4 cores): independent copies of the simulation on
  other landscapes, each in its own thread pool. Every `migration_interval` simulated seconds the
  best genomes migrate between worlds through a shared board. The world you watch keeps
  receiving the best bodies and brains evolved anywhere (an island-model genetic algorithm). On
  this 24-core machine, 6 background worlds ran about 7,400 steps per second in total, against
  about 1,300 for one world alone, without slowing the watched world. The Performance panel shows
  CPU use, GPU busy time and brain memory live.
- **Balancing CPU and GPU:** physics fills the CPU long before small brains fill the GPU, so brain
  size is steered to fill it.
  - *How it's steered:* at Max speed, the runner adds up every world's GPU time on brains and
    compares it with `gpu_target` (55% by the GPU's own timer since 2026-10-25, so at least 10%
    of the GPU stays free for the desktop; 50% showed as roughly 70% in nvidia-smi, and 70% as
    84–97%).
  - *Below the target:* brains get cheaper to run (a floating energy price) and tend to grow
    when they mutate.
  - *Above it:* they get dearer and tend to shrink.
  - *Who decides:* evolution still picks which brains do well. The steering only sets the economy
    and the drift. The Performance panel shows the GPU share and the going price.
  - *Measured* with six background worlds at Max: brains of about 45, 320 and 630 neurons kept
    the GPU about 7%, 14% and 40% busy by its own timer (nvidia-smi read 29–39%, 43% and 59%),
    with no loss of speed. Around a thousand neurons reaches the target.
  - *Why the readings differ:* system monitors read higher than the GPU's own timer, because they
    count any moment a kernel is active.
  - *Turning it off:* set `gpu_target` to 0 for a fixed brain price.
  - *Balance run:* six background worlds at Max for 14 minutes. Brains grew from about 45 to about
    600–800 neurons by minute 8, then settled around 350–650. The GPU's own timer stayed near the
    target, nvidia-smi read 84–97% (that run used a 70% target), and the CPU stayed at about 17
    cores with no loss of speed.
- **NPU:** still not used. With brains this big, the work is large batched matrix arithmetic the
  GPU does at hundreds of GB/s. The NPU wants static compiled shapes, while every creature here
  has a different brain size and new weights at every birth.

## Doing without the sky

The aim is a population that keeps itself going by breeding, and keeps walking and foraging while it
does. A new world starts with the settings that came closest (`SimParams::for_new_world`, 2026-12-26);
a saved world keeps its own. The test: grow a world with the rain on, turn it off
(`evolve-headless --at 120:min_population=0`), and count births per death from then on. One or more
lasts. (Children per life reads too high: both parents of a pair count the child.) In 220 m worlds
seeded from a zoo, one or two seeds each:

| settings | births per death, first hour of rain | without it, next half hour | moved a minute, first hour | lasted without rain |
|---|---|---|---|---|
| the defaults before (one seed) | 0.01 | | 11 m | under 10 min |
| cheaper living, richer plants, breeding alone made possible | 0.48, 0.53 | 0.92, 0.95 (20 min) | 8–10 m, falling to 2 without rain | 20 min and on |
| and only food found away from home lets a creature breed | 0.30, 0.34 | 0.70, 0.64 | 13–14 m | 15–40 min |
| and more plants, cheaper bodies, a pool that favors long lines (new worlds) | 0.60, 0.71 | 0.88, 1.04 | 14 m, 9–10 later | 50–60 min |

The rain stopped after 90 minutes in the first two rows, 60 in the third and 120 in the last, so only
the first hour compares like with like. On their own (one seed each) the plants and cheaper bodies gave
0.62 in that hour and the pool's changes 0.42, so most of the last step is the richer world.

- **Breeding alone never worked.** A full parent could give its child at most 0.225 energy per kg, and
  a child needed 0.25. Parents now top the child up as long as they keep 30% of what the body left.
- **Left to themselves, creatures stop walking.** Without the rain, the lines that lasted turned
  within the hour into 30–60 kg lumps that ate the plant they were born beside and bred there.
  Slower regrowth didn't stop it. Counting only food eaten away from home (`breeding_food_away`) did.
- **It isn't there yet.** Walkers come close to a birth per death, but about 80 of them is a small
  population, and a few bad minutes end it. So the rain stays on in new worlds, down to
  `min_population` (30).
- **What didn't help:** an inborn reflex that turns a creature toward food, a bigger start in life for
  children, and letting a lone parent breed at 70% full instead of 90%.

## What tuning taught

The default parameters come out of a series of headless runs, compared across three seeds rather
than single runs, because evolution's "takeoff" moment varies a lot from run to run.

**Caveat:** every lesson below was learned while a bug made motor work free (fixed 2026-10-22).
Motion now costs energy, so these conclusions may no longer hold and deserve re-testing.

- **Measure progress, not motion.** Distance was first tallied once a second, and the gene pool
  promptly selected creatures that flailed violently in place. Distance now counts net progress
  over 5-second windows, and median travel went from 0.35 m to about 4 m per 10 seconds.
- **Don't subsidize size.** Raindrops used to start with energy in proportion to body mass, so
  evolution bred 300 kg creatures that sat still and starved slowly. Starting energy is now a
  fixed amount, and evolved bodies settle near 100 kg.
- **Easier isn't faster.** Cheaper metabolism, richer food and cheaper breeding all slowed the
  evolution of walking. Longer lives mean fewer deaths, so the gene pool sees fewer evaluations,
  and cheap breeding rewards sitting next to a neighbor more than finding food. With the cheapest
  breeding, walking failed to emerge in 2 of 3 seeds within 90 minutes.
- **Recurrent brains beat feed-forward ones.** Across three seeds at 90 minutes, switching to the
  recurrent brains raised average distance per lifetime from 58 m to 77 m and food from 28 to 37,
  with births holding steady.
- **Lifetime learning has to be fed the right signals.**
  - *Plain Hebbian:* the first version strengthened whatever the brain did at the instant of a
    reward. Learned changes stayed at 2–3% of the inherited weights, and switching it off made no
    measurable difference.
  - *Twin test:* the rebuilt version, with exploration, traces and surprise, was measured by
    dropping the gene pool's 48 genomes into a world twice, once learning and once not.
  - *Eating as a reward hurt:* when eating itself was a reward, the learners ate less (41 vs 60
    at four times the rate). Meals happen standing still, so crediting the leg movements just
    before them scrambled good gaits.
  - *Approach and pain:* learning movement only from closing in on what's needed (and from pain)
    removed that harm. Learning now reaches 25–30% of the inherited weights in 20 minutes.
  - *No clear gain yet:* in 8-minute twin runs the learners are not clearly better (51.6 vs 53.0,
    55.0 vs 45.6 and 46.4 vs 56.4 across three settings, within noise). Lives are short (about
    two minutes in that world), and the real payoff, lessons passed down and built on, needs
    long evolution runs to measure.
- **Help with mating backfires.** Dropping raindrops next to compatible relatives
  (`rain_near_kin`) raised births in one seed but stopped walking from evolving in two of three.
  Breeding without moving gets rewarded, so it's off by default.
- **Score only what a creature went and got.** Rain brings about 220 creatures a minute that
  live about a minute each, so the 48-genome pool keeps the luckiest of some 13,000 lives an
  hour. Tested for an hour across three seeds against a world where all rain is random
  (2026-10-24):
  - *Food anywhere:* pool-bred creatures moved half as far as random ones and ate no more.
    Cheaper metabolism (0.004) changed nothing.
  - *Food only away from the landing spot* (`score_food_away`): the pool switched to sitting
    and biting. A kill was worth 3 and came from whatever landed against a creature's head, and
    pool creatures made 4–5 times as many kills as random ones while barely moving.
  - *Averaging three lives per genome* (`pool_retest`) made that worse: sitting and biting is
    heritable, so retests confirmed it (3.4 m a minute against 7). Off by default.
  - *Kills only away too:* kills were still a third to two thirds of what got lives into the
    pool. A creature bounces a few meters on landing, and in the thick of the rain someone is
    always near.
  - *No score for kills* (`score_kill` 0): what gets lives into the pool is now food (about
    three quarters) and travel. In five seeds, pool-bred creatures ate 1.2–1.8 times as much as
    random ones in the same world, brought back 1.9 times as much from away, and travelled as
    far. Comparing within one world matters: worlds drift (eating fell in an all-random world
    too), so world against world hid the gain.
  - *Cheaper metabolism* (0.004) on top: the pool's creatures paid half the muscle energy per
    meter that random ones did, but more mouths per plant meant everyone ate less. Left at
    0.012 (0.007 in new worlds since 2026-12-26).
  - Still nobody survives on what they find: the best pool creatures eat about 12 a minute
    against 35 of resting burn, nobody is born, and none close in on food they can sense more
    than chance would.
- **One thread pool for many worlds wastes the machine.** With all worlds sharing one pool, eight
  of them ran about 4,000 steps per second. With a pool per world, seven ran about 7,400.

Where the defaults stood in October after 3 simulated hours (it varies a lot from world to world): food
intake covers about 40–50% of what a creature spends, and births are about 20–40% of all
arrivals (the rest rain in). Mating is limited mostly by proximity: when a creature is ready, a
willing partner is in range well under 1% of the time. The population is rain-sustained until
walking and foraging evolve, and it leans more on births the longer a world runs. The background
worlds exist to speed that up.

## Layout

```
crates/evolve-sim   headless core (no Bevy): terrain, genome, brain (CPU reference), GPU brains
                    (gpu.rs, brain.wgsl), body building, physics, ecology, background worlds
                    (islands.rs), the zoo, save/load, the sim thread, the evolve-headless binary
crates/evolve       the Bevy app: sky, ocean, terrain, plants and weather (env.rs, sky.rs, water.rs,
                    trees.rs, grass.rs, weather_fx.rs, shaders/), entity mirroring, creatures' looks
                    (skin.rs), camera and director, sound (audio.rs, audio/synth.rs), zoo preview,
                    tools, egui UI (ui.rs, theme.rs)
```

Tests: `cargo test --release -p evolve-sim`. These check:
- random body plans (including snakes, knees, tentacles and paddles) and the physical stability of
  dozens of random creatures;
- that snakes, tentacles and legs stay within their joints' range;
- thirst and drinking;
- rain draining to the sea through every point, streams forming in valleys and cutting them
  deeper (within the limit, never below the sea floor), streams shrinking after rain, a hollow
  filling with a level pond that outlasts a short dry spell and shrinks in a long one, lake water
  conserved (gained only from rain, lost only to evaporation or the sea, even when earth is piled
  into a pond), creatures floating in a lake and drowning in one without buoyancy, worlds saved
  before these layers loading, feet wearing paths that plants avoid, and drinking from a stream;
- that old brains behave exactly the same after the upgrade;
- that the learning rule learns (a toy task where reward follows one output), that the GPU hands
  back exactly what a brain learned, and that parents pass on the set fraction of it;
- the neuron bounds under mutation;
- GPU and CPU brains agreeing;
- death and meat, rain, user commands and terrain regeneration;
- the zoo;
- the weather's day length and rain statistics;
- the sound mix (each sound within 1.5 dB of its target loudness), and that a fall from the sky
  lands with a thud;
- an exact save/load round trip.
`cargo test --release -p evolve-sim --test diag -- --ignored --nocapture` prints tuning
diagnostics.

Performance probes: `--no-vsync`, `--no-shadows` and `--no-ui`, combined with `--screenshot`,
print the mean frame time at exit.

The app also has a scripted self-check, which grabs and drags the creature at the screen center
and screenshots the result:

```
cargo run --release -p evolve -- --load world.evo --pick-test --screenshot out.png --frames 420
```

## License

MIT. See [LICENSE](LICENSE).
