//! The help window: a guide to the controls and to every dynamic of the world, one topic at a
//! time. Numbers come from the current params, so the text stays true when they're changed.

use bevy_egui::egui::{self, RichText};
use evolve_sim::SimParams;
use evolve_sim::genome::{MAX_LIMB_GENES, MAX_PARTS, MAX_SPINE};

use crate::theme::{self, Place};

#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub enum Topic {
    #[default]
    Start,
    Controls,
    Watching,
    Bodies,
    Brains,
    Learning,
    Energy,
    Food,
    Water,
    Breeding,
    Fighting,
    Evolution,
    Land,
    Weather,
    Voices,
    Worlds,
}

impl Topic {
    const ALL: [Topic; 16] = [
        Topic::Start,
        Topic::Controls,
        Topic::Watching,
        Topic::Bodies,
        Topic::Brains,
        Topic::Learning,
        Topic::Energy,
        Topic::Food,
        Topic::Water,
        Topic::Breeding,
        Topic::Fighting,
        Topic::Evolution,
        Topic::Land,
        Topic::Weather,
        Topic::Voices,
        Topic::Worlds,
    ];

    /// The topic whose title starts with `name` (ignoring case).
    pub fn named(name: &str) -> Option<Topic> {
        let name = name.to_lowercase();
        Topic::ALL.into_iter().find(|t| t.title().to_lowercase().starts_with(&name))
    }

    fn title(self) -> &'static str {
        match self {
            Topic::Start => "Getting started",
            Topic::Controls => "Controls",
            Topic::Watching => "Watching",
            Topic::Bodies => "Bodies and muscles",
            Topic::Brains => "Brains and senses",
            Topic::Learning => "Learning in life",
            Topic::Energy => "Energy",
            Topic::Food => "Plants and meat",
            Topic::Water => "Water and breath",
            Topic::Breeding => "Breeding",
            Topic::Fighting => "Fighting",
            Topic::Evolution => "Evolution and scores",
            Topic::Land => "Land and water",
            Topic::Weather => "Day and weather",
            Topic::Voices => "Voices",
            Topic::Worlds => "Worlds and the zoo",
        }
    }
}

pub fn help_window(ctx: &egui::Context, open: &mut bool, topic: &mut Topic, p: &SimParams) {
    theme::window(ctx, "Help", Place::Middle, egui::vec2(820.0, 600.0))
        .open(open)
        .resizable(true)
        .show(ctx, |ui| {
            ui.horizontal_top(|ui| {
                ui.vertical(|ui| {
                    ui.set_width(168.0);
                    // Scrolls in a low window, which it would hold open past the screen's end.
                    egui::ScrollArea::vertical().id_salt("help_topics").auto_shrink([false, false]).show(ui, |ui| {
                        for t in Topic::ALL {
                            // As wide as the list, so the whole row can be clicked.
                            let row = egui::Button::selectable(*topic == t, (t.title(), egui::Atom::grow())).min_size(egui::vec2(160.0, 0.0));
                            if ui.add(row).clicked() {
                                *topic = t;
                            }
                        }
                    });
                });
                ui.separator();
                ui.vertical(|ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("help_text")
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            // Lines short enough to read, however wide the window.
                            ui.set_max_width(ui.available_width().min(640.0));
                            ui.label(RichText::new(topic.title()).size(22.0).color(theme::BRIGHT));
                            ui.add_space(4.0);
                            page(ui, *topic, p);
                        });
                });
            });
        });
}

fn para(ui: &mut egui::Ui, text: impl Into<String>) {
    ui.add(egui::Label::new(text.into()).wrap());
    ui.add_space(4.0);
}

fn bullet(ui: &mut egui::Ui, text: impl Into<String>) {
    ui.horizontal_top(|ui| {
        ui.colored_label(theme::BRASS, "•");
        ui.add(egui::Label::new(text.into()).wrap());
    });
}

fn sub(ui: &mut egui::Ui, title: &str) {
    ui.add_space(4.0);
    theme::subheading(ui, title);
}

/// A number without trailing zeros.
pub fn num(v: f32) -> String {
    let s = format!("{v:.3}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s == "-0" { "0".into() } else { s.into() }
}

fn pct(v: f32) -> String {
    format!("{}%", num(v * 100.0))
}

/// Simulated seconds, in seconds, minutes or hours.
pub fn dur(s: f32) -> String {
    if s < 120.0 {
        format!("{} s", num(s.round()))
    } else if s < 7200.0 {
        format!("{} min", num((s / 6.0).round() / 10.0))
    } else {
        format!("{} h", num((s / 360.0).round() / 10.0))
    }
}

/// How long a piece of meat holding `e` energy lasts (it loses `decay` of itself per second plus
/// 0.02, and is gone below 0.2).
fn meat_lasts(e: f32, decay: f32) -> f32 {
    const FLAT: f32 = 0.02;
    if decay <= 1e-6 {
        return (e - 0.2).max(0.0) / FLAT;
    }
    let c = FLAT / decay;
    ((e + c) / (0.2 + c)).ln().max(0.0) / decay
}

fn page(ui: &mut egui::Ui, topic: Topic, p: &SimParams) {
    match topic {
        Topic::Start => start(ui, p),
        Topic::Controls => controls(ui),
        Topic::Watching => watching(ui),
        Topic::Bodies => bodies(ui, p),
        Topic::Brains => brains(ui, p),
        Topic::Learning => learning(ui, p),
        Topic::Energy => energy(ui, p),
        Topic::Food => food(ui, p),
        Topic::Water => water(ui, p),
        Topic::Breeding => breeding(ui, p),
        Topic::Fighting => fighting(ui, p),
        Topic::Evolution => evolution(ui, p),
        Topic::Land => land(ui, p),
        Topic::Weather => weather(ui, p),
        Topic::Voices => voices(ui, p),
        Topic::Worlds => worlds(ui, p),
    }
}

fn start(ui: &mut egui::Ui, p: &SimParams) {
    para(
        ui,
        "An island of creatures that evolve. Each is a body of blocks and limbs driven by a neural network, and nothing it does is scripted: walking, swimming, eating, breeding and fighting all have to be found, by evolution over generations and by each creature's own learning while it lives.",
    );
    para(
        ui,
        format!(
            "A life: a creature falls from the sky or is born, looks for food and water, and if it eats well, finds a partner of its own kind and breeds. It dies of hunger, thirst, drowning, bites or old age (after {}). The best lives go into a gene pool that new creatures are bred from, so later generations tend to do better.",
            dur(p.lifespan)
        ),
    );
    sub(ui, "Where to look");
    bullet(ui, "Click a creature (Select tool, key 1) to open its inspector: how it's doing, its traits and its score. Genome there explains every one of its genes; Brain view shows its network working live.");
    bullet(ui, "The right panel lists the species and the leaders (top score, fastest, best hunter...). Click one to follow it.");
    bullet(ui, "The left panel holds every parameter, and changes take effect at once. The numbers in this help are the current settings, so they follow your changes.");
    bullet(ui, "C hands the camera to the director, which goes looking for interesting moments by itself.");
}

fn controls(ui: &mut egui::Ui) {
    sub(ui, "Camera");
    bullet(ui, "Right-drag orbits, middle-drag pans, scroll zooms on what the cursor points at.");
    bullet(ui, "WASD or the arrow keys move, Q and E turn. Shift moves faster, and the farther out the camera is, the faster it goes. Home goes back to see the whole island.");
    bullet(ui, "F follows the selected creature (and opens its brain view). C turns on the director; any camera input takes over again.");
    sub(ui, "Tools (keys 1 to 8)");
    bullet(ui, "1 Select: click a creature to inspect it, or hold and drag to carry it, or a boulder (scroll lifts it).");
    bullet(ui, "2 Plant food, 3 drop meat, 4 place a rock, 5 place a boulder, 6 drop a creature, 7 remove things, 8 scatter stones. The powers are in the Powers menu. A ring on the ground shows how far each reaches.");
    sub(ui, "Keys");
    bullet(ui, "Space twice pauses (once runs again: a single press only asks, as Space is easy to hit by mistake), . steps once, + and - change speed (a quarter of real time up to Max).");
    bullet(ui, "F5 quick save, F9 quick load (asks first; F9 again says yes). Save / Load in the toolbar lists every saved world.");
    bullet(ui, "F12 saves a picture of the window, in the folder beside the saves; R or F10 starts or stops recording a video, in the director's view too.");
    bullet(ui, "M mutes (the volume slider is in the toolbar). H opens this help.");
    bullet(ui, "Delete removes the selected creature; Esc, or closing its inspector, lets it go.");
    sub(ui, "Toolbar");
    bullet(ui, "Pause, Step and Speed run the world. Beside them: how long it has run, how fast it runs against real time, and frames a second.");
    bullet(ui, "Director hands the camera over, Record makes a video, and the slider and Mute set the sound.");
    bullet(ui, "Save / Load lists every saved world; New world… starts over with the current parameters. Both ask before they replace the world on screen.");
    bullet(ui, "Zoo keeps the best creatures from every world. Reports graphs how each world has done over the days. Computer graphs how much of the CPU, GPU and memory evolve uses against other programs. Settings holds this computer's own settings: low priority mode, the size of text and panels, and graphics. Help is this guide.");
    bullet(ui, "A button that opens a window stays lit while the window is open. Hover over any control to see what it does and its key.");
    sub(ui, "Panels");
    bullet(ui, "Left: every parameter, in groups that open with a click. One that's off its default has its name in brass (double-click the name to set it back), its group says how many are, and Only changed lists them all. Those marked ⟳ under World shape the terrain and apply on Regenerate terrain, which keeps all the life; New world starts over.");
    bullet(ui, "Right: the world in numbers, the species, the leaders, charts of its history (click a name over a chart to hide its line or bring it back: the scale fits those shown), and the latest events, which also show at the bottom for a few seconds.");
    bullet(ui, "The clock at the end of the toolbar (at the top of the screen in the director's view) shows the day and the time of day, with the sun or the moon on its way across the sky.");
    sub(ui, "Powers");
    para(ui, "The Powers menu on the toolbar's second row holds the acts of god; pick one, then click where it should fall.");
    bullet(ui, "Call a storm brings a storm down on the whole island for four minutes; the menu can calm it early.");
    bullet(ui, "Meteor: click a spot and a meteor comes down on it. It digs a crater, kills what it lands on, hurts and throws everything within 16 m, scorches the plants and trees, and burns.");
    bullet(ui, "Whirlwind: click a spot and a whirlwind touches down there and wanders the island for 25 seconds, lifting creatures and boulders, whirling them round and flinging them out, and tearing up plants.");
    bullet(ui, "Raise land and Lower land: hold and sweep to reshape the island (the brush sets how wide). Raised out of the sea, it's new land; sunk below it, the sea comes in.");
    bullet(ui, "Spring: click to make an eternal spring. Whatever the weather, its water creeps downhill, fills the first hollow in its way, then spills over the rim and runs on, wearing a channel as it goes; click it again to stop it.");
    bullet(ui, "Earthquake: click to split the land across your view: a crack opens, one side heaves up, and everything within 70 m shakes for six seconds.");
    bullet(ui, "Land from the sky: click and a chunk of land falls there, raising a hill (out of the sea, new land) and crushing what's under it.");
    bullet(ui, "Manna: click and food falls from heaven there, a ring of full-grown plants.");
    bullet(ui, "Tsunami: click a shore and a great wave rolls in from the sea beyond it across the island, flooding the low ground, carrying creatures off and holding them under, and washing away the plants it covers.");
    bullet(ui, "Totem: pick love, war or fear, then click to raise one (click it again to take it down). Within 16 m, love drives creatures to breed (they still have to pay for each child), war to bite and go at each other, and fear makes them want to run (it hurts, they know where it is, and getting away is a relief).");
}

fn watching(ui: &mut egui::Ui) {
    sub(ui, "The director (C)");
    para(ui, "A camera that runs itself. It looks for something worth seeing (a kill, a birth, a new generation, a fight, a creature in trouble in the water, the best swimmer, the fastest walker, the strangest body, sunrise, storms) and circles it, gliding from one to the next. Each shot lasts its own time, mostly 10 to 25 seconds and now and then much longer, and a caption says what you're looking at. Moving the camera yourself, or C, takes back control. Space twice pauses the world in any view; a notice at the top says when it is.");
    sub(ui, "The inspector");
    para(ui, "Click a creature to see its energy, health, breath, water and mating drive, its body and traits, what it has done in life and its score. Buttons follow it, feed it, clone it, kill it, remove it, or keep it in the zoo.");
    bullet(ui, "Genome: every gene, what it does, and where it sits in its possible range.");
    bullet(ui, "Feed, Kill and Remove are acts of god, and they look it: feeding is a blessing (a shaft of golden light, a glow, a choir), killing a smite (lightning out of a clear sky, then fire), removing takes the creature up in a shaft of white light.");
    bullet(ui, "Blessing of heaven (in the creature's inspector, on and off): it glows gold and can't die (whatever would kill it leaves it at half its energy and health; Kill lifts the blessing first), and every simulated hour (heaven_mutation_interval) it's remade where it stands from a mutated copy of its genome, a new body and brain, the same creature otherwise.");
    bullet(ui, "Brain view: the network live. The Network tab draws the strongest connections, orange exciting and blue inhibiting; the Neural tab draws the same brain as nerve cells with spikes running down axons to the muscles; the 3D tab shows every neuron it has, in a brain you can turn (drag) and zoom (scroll), with up to 100,000 of its strongest connections. Sliders set how many neurons and connections each tab shows.");
    sub(ui, "Leaders and species");
    para(ui, "The right panel names who's ahead now (top score, oldest, most evolved, biggest brain, fastest, farthest travelled, biggest eater, most children, best hunter, heaviest, best swimmer) and lists the species. Click any of them to follow it.");
    sub(ui, "Recording");
    para(ui, "R, F10 or the Record button saves the window, panels and overlays included, to a video in ~/Videos at 30 frames a second, with the sound (even if it's muted here). The director's bar has a Record button too, showing how long it has been recording.");
    sub(ui, "Sound");
    para(ui, "Everything you hear is synthesized as it happens: wind, rain, surf and thunder, the creatures' calls in their own voices, thuds of bodies landing, bites, births and splashes. Sounds come from where they happen and fade with distance.");
}

fn bodies(ui: &mut egui::Ui, p: &SimParams) {
    para(
        ui,
        format!(
            "A body is built from its genome: a torso (the head end, with the eyes and the mouth at its front), a spine of 0 to {MAX_SPINE} more segments trailing behind it, and {MAX_LIMB_GENES} limb genes that can each be on or off. A body has at most {MAX_PARTS} parts. A creature's Genome window shows how its body comes from its genes."
        ),
    );
    sub(ui, "Shapes");
    bullet(ui, "No spine and no limbs: a single block that can only roll and twitch. A spine makes a snake (bending side to side) or a caterpillar (bending up and down).");
    bullet(ui, "A limb has 1 to 3 segments (thigh, shin, foot) and grows from any body segment or from the tip of an earlier limb. It can be mirrored into a pair, and its tip can be a flat paddle.");
    bullet(ui, "The size gene scales every part; mass grows with its cube.");
    sub(ui, "Joints");
    bullet(ui, "Hinges bend about one axis. Knees bend mostly one way, a quarter as far the other, like real knees and elbows.");
    bullet(
        ui,
        format!(
            "Swivels bend about two axes: a hip or shoulder, or, all the way down a limb, a tentacle. More flexible, but each unit of their work costs {}x a hinge's (swivel_energy_cost).",
            num(p.swivel_energy_cost)
        ),
    );
    bullet(ui, "Every joint's range of motion is in its genes, and the physics enforces it.");
    sub(ui, "Muscles");
    bullet(
        ui,
        format!(
            "Each joint has a motor that works like a servo: it holds the angle the brain asks for against any load, up to {} N·m per kg of body (motor_torque_per_kg) times the limb's strength gene, and pushes with all of it once the joint is forced {} rad off (motor_reach). So a leg on the ground can lift and push the whole body.",
            num(p.motor_torque_per_kg),
            num(p.motor_reach)
        ),
    );
    bullet(
        ui,
        format!(
            "The angle a joint aims for moves at most {} rad/s for a half-meter segment (max_joint_speed), slower for longer ones, so limbs swing rather than snap.",
            num(p.max_joint_speed)
        ),
    );
    bullet(ui, "Muscles burn energy for the work they do and oxygen for their power (see Energy and Water and breath). Short of breath, they weaken.");
    sub(ui, "Physics");
    para(
        ui,
        format!(
            "The whole body is one articulated system, so a limb pushing on the ground has to lift the body's real weight. Bodies are {} kg/m³ against water's {} (body_density, water_density), so they barely float. Ground friction is {}, gravity {} m/s². As a guard against glitches, parts are held under {} m/s and {} rad/s.",
            num(p.body_density),
            num(p.water_density),
            num(p.ground_friction),
            num(p.gravity),
            num(p.max_body_speed),
            num(p.max_body_spin)
        ),
    );
}

fn brains(ui: &mut egui::Ui, p: &SimParams) {
    para(
        ui,
        format!(
            "Each creature has a recurrent neural network that runs {} times a second (brain_hz). Every hidden neuron feeds back into every other one, so a brain keeps a state from moment to moment: memory, rhythms, plans.",
            num(p.brain_hz)
        ),
    );
    sub(ui, "Size and cost");
    bullet(
        ui,
        format!(
            "Brains made from scratch have about {} hidden neurons. They grow or shrink by about 20% in {} of births, up to {} neurons (brain_min_neurons, brain_resize_rate, brain_max_neurons).",
            p.brain_min_neurons,
            pct(p.brain_resize_rate),
            p.brain_max_neurons
        ),
    );
    bullet(
        ui,
        format!(
            "A brain costs {} energy a second per million connections (brain_energy_cost), and connections grow with the square of the neurons, so a big brain has to pay for itself. The price follows how busy the GPU is: with room to spare brains get cheaper and tend to grow.",
            num(p.brain_energy_cost)
        ),
    );
    sub(ui, &format!("Senses ({})", evolve_sim::brain::N_IN));
    bullet(ui, "Its own state: energy, health, breath, thirst, age, an internal rhythm, its posture and speed, every joint angle, how much earth it carries, pain, how deep in water it is.");
    bullet(
        ui,
        format!(
            "The direction and closeness of the nearest plant, meat, open water and creature within {} m (sense_radius), and of the nearest possible mate.",
            num(p.sense_radius)
        ),
    );
    bullet(ui, "About that creature: how related it is, its size and how aggressive it is.");
    bullet(ui, "The nearest loose stone it could lift (direction and closeness), and whether it holds something in its mouth.");
    bullet(ui, "Where the nearest totem of fear stands, and how close (getting away from it is a relief).");
    bullet(
        ui,
        format!("Three obstacle rays {} m long (ray_length), ahead and to each side.", num(p.ray_length)),
    );
    bullet(ui, "The mating drive, the loudest call it hears (direction, loudness, pitch, and whether it sounds like kin), and three memory values it writes itself.");
    sub(ui, &format!("Actions ({})", evolve_sim::brain::N_OUT));
    bullet(ui, "A target angle for every joint axis.");
    bullet(ui, "Eat, attack, mate, call (and its pitch), dig, pile earth, grip (pick up or let go), throw, and the three memory values.");
    bullet(ui, "The aggression, libido and appetite genes add a built-in leaning to attack, mate and eat.");
}

fn learning(ui: &mut egui::Ui, p: &SimParams) {
    para(ui, "Besides evolving over generations, each creature learns while it lives, by trial and reward.");
    bullet(
        ui,
        format!(
            "Trying things: each joint's movement wanders a little around what the brain asks for (the explore gene, times exploration = {}).",
            num(p.exploration)
        ),
    );
    bullet(ui, "Remembering what was tried: each connection keeps a fading trace of recent variations (the trace_time gene: how many seconds back a reward can reach).");
    bullet(ui, "Learning from surprise: when things go better than usual, the traced variations are written into a learned layer over the inherited wiring; when worse, the opposite.");
    bullet(ui, "What feels good: eating, drinking and mating, in proportion to need; closing in on food when hungry, on water when thirsty, on a mate when the drive is up (the seek gene sets how much). Pain feels bad.");
    bullet(
        ui,
        format!(
            "Lessons fade back toward the inherited wiring with a half-life of {} (learned_memory). The plasticity gene sets how fast each creature learns, times learning_rate = {}.",
            dur(p.learned_memory),
            num(p.learning_rate)
        ),
    );
    bullet(
        ui,
        format!(
            "Inheriting lessons: {} of what a parent has learned is written into the genes it passes on (learned_inheritance), so lineages build on what their ancestors figured out.",
            pct(p.learned_inheritance)
        ),
    );
}

fn energy(ui: &mut egui::Ui, p: &SimParams) {
    let rest60 = p.basal_metabolism * 60f32.powf(0.75);
    para(
        ui,
        format!(
            "Energy comes only from eating. A creature stores up to {} per kg of body (energy_per_mass), and one with none left starves. Creatures that fall from the sky start with {} (start_energy), or less if that's more than they can store.",
            num(p.energy_per_mass),
            num(p.start_energy)
        ),
    );
    sub(ui, "What it costs");
    bullet(
        ui,
        format!(
            "Living: {} x mass^0.75 a second (basal_metabolism), {} a second for a 60 kg body. Armor adds up to half again, big lungs up to 30%.",
            num(p.basal_metabolism),
            num(rest60)
        ),
    );
    bullet(ui, "Thinking: the brain's cost (see Brains and senses).");
    bullet(
        ui,
        format!(
            "Moving: {} per joule of work the muscles do (motor_energy_cost), {}x that for swivels. Ordinary movement costs little; thrashing about costs about twice resting.",
            num(p.motor_energy_cost),
            num(p.swivel_energy_cost)
        ),
    );
    bullet(
        ui,
        format!(
            "Healing: {} health a second, at half an energy per point of health (health_regen).",
            num(p.health_regen)
        ),
    );
    bullet(
        ui,
        format!(
            "Calling (up to {} a second at full voice), biting ({} a bite), and moving earth ({} per m³).",
            num(p.call_cost),
            num(p.attack_cost),
            num(p.dig_cost)
        ),
    );
    bullet(ui, "Children: a child's body and its first energy come from its parents (see Breeding).");
    sub(ui, "Breath");
    para(
        ui,
        format!(
            "Muscles also burn oxygen in proportion to their power per kg ({} per W/kg each second, exertion_oxygen). Hard work can outpace breathing, and below 30% breath the muscles weaken, so a sprinter has to pace itself.",
            num(p.exertion_oxygen)
        ),
    );
}

fn food(ui: &mut egui::Ui, p: &SimParams) {
    sub(ui, "Plants");
    para(ui, "Plants are the base of all food. There are two kinds: grass, drawn as low bushes, which stays small and soft, and trees.");
    bullet(
        ui,
        format!(
            "Grass and tree seedlings hold up to {} energy and gain up to {} a second (plant_max_energy, plant_growth), {} faster in a downpour (rain_plant_growth) and up to {} faster beside a stream, pond or lake, less with distance, none 5 m away (water_growth; trees too).",
            num(p.plant_max_energy),
            num(p.plant_growth),
            pct(p.rain_plant_growth),
            pct(p.water_growth)
        ),
    );
    bullet(ui, "They grow best on gentle, fertile slopes just above the shore, and poorly toward the peaks, on steep ground and on trampled paths. Nothing grows in a stream or a pond, and flooded plants wither.");
    bullet(
        ui,
        format!(
            "Grown grass drops seeds up to {} m away (plant_spread_radius), and {} new plants a second sprout at random spots (plant_spawn_rate), {} of them tree seedlings (tree_seedling_share), up to {} grass plants (plant_max_count).",
            num(p.plant_spread_radius),
            num(p.plant_spawn_rate),
            pct(p.tree_seedling_share),
            p.plant_max_count
        ),
    );
    if p.plant_lifespan > 0.0 {
        bullet(
            ui,
            format!(
                "Full-grown grass that isn't eaten dies back after about {} on average (plant_lifespan), making room for new plants anywhere.",
                dur(p.plant_lifespan * 60.0)
            ),
        );
    } else {
        bullet(ui, "Grass lives until it's eaten (plant_lifespan 0), so once the world is full, new plants only grow where grazing made room.");
    }
    sub(ui, "Trees");
    bullet(
        ui,
        format!(
            "A seedling is soft and as easy to eat as grass, so grazing can stop a tree before it starts. One that grows full uneaten, at least {} m from any tree (tree_min_spacing), turns woody: a sapling that grows over about {} (tree_growth_time; slower on poor ground) to about {} m tall (tree_height, each within a fifth of it), up to {} trees and seedlings in all (tree_max_count).",
            num(p.tree_min_spacing),
            dur(p.tree_growth_time),
            num(p.tree_height),
            p.tree_max_count
        ),
    );
    bullet(ui, "From 2 m up a tree's trunk is solid: creatures and stones bump into it and go around, and eyes see it.");
    bullet(
        ui,
        format!(
            "Wood is hard to eat: gnawing a trunk gives {} of a bite (wood_bite), and a full-grown tree holds {} energy of wood (tree_wood). A tree gnawed below half its wood stops growing and bearing until it heals; with none left it dies.",
            pct(p.wood_bite),
            num(p.tree_wood)
        ),
    );
    bullet(
        ui,
        format!(
            "From half its full height a tree bears fruit, up to {} a minute when full-grown on good ground (fruit_rate), each worth {} (fruit_energy). Fruit hangs in the crown, where only a mouth that reaches it can eat it, for {} (fruit_hang_time), then falls. On the ground anyone can eat it; uneaten, it rots away in {} (fruit_rot_time), and {} of the time it sprouts a seedling where it lay (fruit_sprout).",
            num(p.fruit_rate),
            num(p.fruit_energy),
            dur(p.fruit_hang_time),
            dur(p.fruit_rot_time),
            pct(p.fruit_sprout)
        ),
    );
    bullet(
        ui,
        format!(
            "Creatures can knock food about: a body part moving faster than 0.8 m/s through fallen fruit or meat sends it its way at {} of its speed (knock_strength), and a trunk struck faster than {} m/s drops some of the tree's hanging fruit, more the harder the blow (shake_speed).",
            pct(p.knock_strength),
            num(p.shake_speed)
        ),
    );
    bullet(
        ui,
        format!(
            "Grown trees send {} seeds a minute off on the wind (tree_seed_rate), which carries them for as long as they take to fall from the crown at {} m/s (seed_fall_speed): about {} m from a 10 m tree in a 3 m/s breeze, across the island in a storm.",
            num(p.tree_seed_rate),
            num(p.seed_fall_speed),
            num((3.0 * 7.0 / p.seed_fall_speed.max(0.05)).round())
        ),
    );
    bullet(ui, format!("Trees live about {} (tree_lifespan), then die and fall, dropping their fruit.", dur(p.tree_lifespan)));
    sub(ui, "Eating");
    bullet(
        ui,
        format!(
            "With its eat output on, a creature bites the nearest grass, seedling, fruit or meat within {} m of its mouth (eat_reach), taking {} energy a second times its size gene (bite_rate). It gnaws wood only with nothing else in reach. A full creature can't eat.",
            num(p.eat_reach),
            num(p.bite_rate)
        ),
    );
    bullet(ui, "The diet gene decides what it gets out of it: plants, fruit and wood give (1 - diet) of their energy and meat gives diet, at least 5% each; the rest is wasted. A pure plant-eater gets nothing much from meat, and the other way round. With both in reach it eats whichever suits it better.");
    bullet(ui, "Its plant sense points at the nearest plant food it could eat: grass, a seedling, fallen fruit, or fruit hanging within its reach, never at wood.");
    sub(ui, "Meat");
    bullet(
        ui,
        format!(
            "A dead creature leaves a piece of meat at each body part: {} energy per kg of body (meat_per_mass) plus half the energy it still held. One that fell from the sky cost nothing to make, so it leaves meat only if something killed it, {} per kg (sky_meat_per_mass); starved, drowned or old, it leaves nothing.",
            num(p.meat_per_mass),
            num(p.sky_meat_per_mass)
        ),
    );
    bullet(
        ui,
        format!(
            "Meat rots: it loses {} of its energy a second (meat_decay) and a little more, and is gone when almost nothing is left. A 10-energy piece lasts about {}, a 30-energy piece {}, a 100-energy piece {}.",
            pct(p.meat_decay),
            dur(meat_lasts(10.0, p.meat_decay)),
            dur(meat_lasts(30.0, p.meat_decay)),
            dur(meat_lasts(100.0, p.meat_decay))
        ),
    );
    bullet(ui, "A body costs its parents the meat it will leave, so meat-eaters can't live on their own dead, and a body from the sky leaves none of its own, so the population floor can't rain free meat: in the end all food comes from plants, and from the energy creatures falling from the sky bring with them.");
}

fn water(ui: &mut egui::Ui, p: &SimParams) {
    sub(ui, "Thirst");
    bullet(
        ui,
        format!(
            "A full creature runs dry in {} (thirst_time), then loses {} health a second (dehydration_damage).",
            dur(p.thirst_time),
            num(p.dehydration_damage)
        ),
    );
    bullet(
        ui,
        format!(
            "With its mouth in any water (sea, lake, pond or stream) it drinks {} of a full drink a second (drink_rate). Rain gives {} a second in a downpour (rain_drinking).",
            pct(p.drink_rate),
            pct(p.rain_drinking)
        ),
    );
    sub(ui, "Breath");
    bullet(
        ui,
        format!(
            "Head out of water, it breathes back {} of a full breath a second (breath_rate), 0.6 to 1.4 times that by its lung gene, less whatever its muscles are burning.",
            pct(p.breath_rate)
        ),
    );
    bullet(
        ui,
        format!(
            "Head under, it holds its breath for {} (breath_time) times 0.3 to 2 by its lung gene, and less if it works hard. Then it drowns, losing {} health a second (drowning_damage).",
            dur(p.breath_time),
            num(p.drowning_damage)
        ),
    );
    bullet(ui, "Big lungs cost up to 30% more resting metabolism.");
    sub(ui, "Swimming");
    para(
        ui,
        format!(
            "Water holds bodies up and drags on them at two points along every part, so a limb sweeping about its joint feels more push at its fast end. The drag has a part that grows with the square of speed (swim_drag = {}), so a fast stroke pushes much harder than a slow recovery: that's what lets paddles, flippers and wriggling bodies swim. Drag is stronger across a part than along it, so a flat paddle swept face-first works like an oar.",
            num(p.swim_drag)
        ),
    );
}

fn breeding(ui: &mut egui::Ui, p: &SimParams) {
    sub(ui, "When two creatures breed");
    bullet(
        ui,
        format!(
            "Both are mature (older than {}, maturity_age), past their cooldown ({} after the last time, mate_cooldown), and have their mate output on.",
            dur(p.maturity_age),
            dur(p.mate_cooldown)
        ),
    );
    bullet(
        ui,
        format!(
            "Both have eaten at least {} energy of food in their lives (breeding_food){}, so births come from foraging, not from the energy a creature fell from the sky with.",
            num(p.breeding_food),
            if p.breeding_food_away {
                format!(", {} m or more from where they fell or were born (breeding_food_away, score_food_away)", num(p.score_food_away))
            } else {
                String::new()
            }
        ),
    );
    bullet(
        ui,
        format!(
            "The one starting it has at least {} of a full energy bar (mate_energy_fraction); the partner half that.",
            pct(p.mate_energy_fraction)
        ),
    );
    bullet(
        ui,
        format!(
            "Their bodies are within {} m (mate_range), and their genes are close enough: a genetic distance under {} (species_threshold). This is what splits the population into species that can't interbreed.",
            num(p.mate_range),
            num(p.species_threshold)
        ),
    );
    bullet(
        ui,
        format!("No births happen above {} creatures (max_population).", p.max_population),
    );
    sub(ui, "What a child costs");
    let body = p.meat_per_mass * 30.0;
    bullet(
        ui,
        format!(
            "First its body, at the meat it will leave when it dies: {} energy per kg (meat_per_mass), split between the parents. A 30 kg child's body costs {} energy, {} from each.",
            num(p.meat_per_mass),
            num(body),
            num(body / 2.0)
        ),
    );
    bullet(
        ui,
        format!(
            "Then each parent gives it {} of what it has left as its starting energy (child_energy_share). If together they can't give at least {} of what the child's body can store (child_start_fraction), and never less than {} (min_child_energy), there's no child.",
            pct(p.child_energy_share),
            pct(p.child_start_fraction),
            num(p.min_child_energy)
        ),
    );
    bullet(ui, "So breeding needs well-fed parents, and a child starts with enough to look for food (with only a floor of 5, most were born with a few seconds' worth and starved at once). Without the body's cost, crowds of meat-eaters once lived on their own dead: every birth was a free body and every death left meat, so they gathered in heaps and bred without ever leaving.");
    sub(ui, "The child");
    bullet(
        ui,
        format!(
            "Its genes are a mix of its parents' (crossover), then mutated, and it inherits {} of what each parent learned. It's born next to its parent.",
            pct(p.learned_inheritance)
        ),
    );
    sub(ui, "The mating drive");
    para(
        ui,
        format!(
            "An urge the brain can sense. It builds while the creature could breed, over about {} (mate_drive_time; half that with the highest libido gene, twice with the lowest), fades when it goes hungry, and resets after mating.",
            dur(p.mate_drive_time)
        ),
    );
    if p.asexual {
        para(
            ui,
            format!(
                "Breeding alone is on: a creature with {} of a full energy bar can bud a mutated copy of itself, paying for all of it.",
                pct(p.asexual_energy_fraction)
            ),
        );
    } else {
        para(ui, "Breeding alone (asexual) is off.");
    }
}

fn fighting(ui: &mut egui::Ui, p: &SimParams) {
    para(ui, "Creatures fight by biting. A bite lands when a creature's torso (its head; the eyes show which end) touches any part of another while its attack output is on. There is no aiming or limb strike: ramming another head-first with attack on is a bite, and limbs and tails only help get into position.");
    sub(ui, "Damage");
    bullet(
        ui,
        format!(
            "A bite takes {} health (attack_damage), from half that for a much smaller biter up to one and a half times for one four or more times heavier.",
            num(p.attack_damage)
        ),
    );
    bullet(ui, "The victim's armor gene cuts the damage by up to 60%. Armor costs up to 50% more resting metabolism.");
    bullet(
        ui,
        format!(
            "Each bite costs the biter {} energy (attack_cost), and it can bite at most once every {} s (attack_cooldown).",
            num(p.attack_cost),
            num(p.attack_cooldown)
        ),
    );
    bullet(ui, "Health is about 100 for a 60 kg creature, less for smaller ones, and heals slowly at a cost in energy.");
    sub(ui, "The victim");
    bullet(ui, "Feels pain (a sense its brain can learn to flee from) and a learning penalty in proportion to the damage. It can bite back on the same terms.");
    sub(ui, "A kill");
    bullet(ui, "A creature whose health runs out within 5 s of a bite counts as killed by its last attacker.");
    bullet(
        ui,
        if p.score_kill > 0.0 {
            format!(
                "A kill adds {} to the killer's score (score_kill, as much as eating that many plants) if made at least {} m from where it fell or was born (score_food_away).",
                num(p.score_kill),
                num(p.score_food_away)
            )
        } else {
            "A kill adds nothing to the killer's score by itself (score_kill): hunting pays through the meat. Scored kills were mostly luck in the thick of the rain, and bred creatures that sat biting whatever came near.".to_string()
        },
    );
    bullet(ui, "The body leaves meat where it lay, for whoever gets to it first.");
    sub(ui, "Sizing each other up");
    para(ui, "Creatures sense the nearest other creature's direction, closeness, size relative to their own, aggression and kinship, so a brain can learn to pick on smaller ones and avoid bigger ones.");
}

fn evolution(ui: &mut egui::Ui, p: &SimParams) {
    sub(ui, "Rain from the sky");
    para(
        ui,
        format!(
            "Creatures fall from {} m (rain_height) to bring the population up to {} (min_population): as fast as they die, plus the gaps up to the minimum and the maximum divided by {} (rain_fill_time), at most one every {} s (rain_interval). Past the minimum the rain eases off, smoothly at both ends, and it stops at {} (max_population), so the population settles between the two. A minimum of 0 turns the rain off. They come from three sources, in proportion to three weights: {} are bred from this world's gene pool (rain_from_world), {} are mutated copies of zoo creatures, so kinds that died out here come back (rain_from_zoo), and {} are random (rain_from_random).",
            num(p.rain_height),
            p.min_population,
            dur(p.rain_fill_time),
            num(p.rain_interval),
            p.max_population,
            pct(sky_share(p)[0]),
            pct(sky_share(p)[1]),
            pct(sky_share(p)[2])
        ),
    );
    sub(ui, "The gene pool and scores");
    para(ui, "The gene pool is a hall of fame of the best lives lately. A life is scored by what it achieved, in plants' worth:");
    bullet(
        ui,
        format!(
            "Eating: 1 per plant's worth ({} energy) of food or meat eaten at least {} m from where it fell or was born (score_food_away){}. Counting every meal rewarded landing beside a plant: big bodies that never walked filled up where they fell and won.",
            num(p.plant_max_energy),
            num(p.score_food_away),
            if p.score_size_exponent > 0.0 {
                format!(", times (100 kg / its mass)^{} so a big body's bigger appetite earns nothing extra (score_size_exponent)", num(p.score_size_exponent))
            } else {
                String::new()
            }
        ),
    );
    bullet(
        ui,
        format!(
            "Hunting: {} per kill (score_kill) made that far away too. Kills used to score 3, which bred heavy bodies that sat still biting whatever landed against them; now hunting pays through the meat it brings unless you raise it.",
            num(p.score_kill)
        ),
    );
    bullet(
        ui,
        format!(
            "Breeding: {} per child (score_child), plus 1 per plant's worth of energy given to children{}.",
            num(p.score_child),
            if p.score_gift_size_exponent > 0.0 {
                format!(", times (100 kg / its mass)^{} since a bigger tank gives more (score_gift_size_exponent)", num(p.score_gift_size_exponent))
            } else {
                String::new()
            }
        ),
    );
    bullet(
        ui,
        format!(
            "Travelling: 1 per 50 m of real progress, counted over 5-second stretches so flailing in place earns nothing, and 1 per {} m closed on food while it has room to eat (score_approach){}.",
            num(p.score_approach),
            if p.score_travel_size_exponent > 0.0 {
                format!(", both times (100 kg / its mass)^{} so big bodies don't win on stride (score_travel_size_exponent)", num(p.score_travel_size_exponent))
            } else {
                String::new()
            }
        ),
    );
    if p.score_line > 0.0 {
        bullet(
            ui,
            format!(
                "Family: the whole score counts {} more for each birth in a row behind it since an ancestor fell from the sky, up to five (score_line).",
                pct(p.score_line)
            ),
        );
    }
    para(ui, "Lasting long earns nothing by itself. The inspector shows each creature's score and its breakdown.");
    para(ui, "A creature bred from the pool is a mutated copy of one of its best, or half the time a cross of two of them, but only of two close enough to interbreed: the pool holds lineages from every world, and a cross of strangers mixes limbs and brain wiring that have nothing to do with each other.");
    sub(ui, "Mutation");
    bullet(
        ui,
        format!(
            "Each gene has a {} chance of changing in a child (mutation_rate), by about {} of its range (mutation_strength).",
            pct(p.mutation_rate),
            pct(p.mutation_strength)
        ),
    );
    bullet(
        ui,
        format!(
            "Rarer structural changes ({}, structural_mutation) add or remove limbs and neurons.",
            pct(p.structural_mutation)
        ),
    );
    sub(ui, "Generations and species");
    para(ui, "A child is one generation past the more evolved of its parents. Creatures whose genes are close enough to interbreed form a species; the right panel lists them.");
}

fn land(ui: &mut egui::Ui, p: &SimParams) {
    sub(ui, "The island");
    para(
        ui,
        format!(
            "A {} m square world with an island in the sea at {} m (world_size, water_level), with hills up to {} m high (terrain_height). The coast follows the hills, with headlands and bays. Parameters marked ⟳ reshape it on Regenerate terrain.",
            num(p.world_size),
            num(p.water_level),
            num(p.terrain_height)
        ),
    );
    sub(ui, "Rain, streams and lakes");
    if !p.hydrology {
        para(ui, "Running water is switched off (hydrology).");
    }
    bullet(ui, "Rain runs downhill. Where enough water gathers from uphill a stream runs (runoff sets how big); streams swell in rain and dwindle over the next half hour or so.");
    bullet(
        ui,
        format!(
            "Rain collects in hollows, holes dug by creatures included: {} mm an hour at full strength from everything draining into them (rain_rate). The water lies level, a full hollow spills over its lowest edge, and lakes lose {} mm an hour to evaporation (evaporation).",
            num(p.rain_rate),
            num(p.evaporation)
        ),
    );
    bullet(ui, "Lakes, ponds and streams are water like the sea: creatures drink, swim and can drown in them.");
    sub(ui, "Wear");
    bullet(
        ui,
        format!(
            "Streams slowly cut their beds deeper, faster with more water, on steeper and on trampled ground (erosion_rate), down to {} m below the original land (erosion_max_depth), but never steeper below their banks than {}° (slump_angle): valleys, not slots.",
            num(p.erosion_max_depth),
            num(p.slump_angle)
        ),
    );
    bullet(
        ui,
        format!(
            "Feet wear the ground they cross, more for heavy and fast creatures (trampling): busy ground turns bare, then to mud when wet, and plants grow poorly on it. Left alone it grows back halfway in {} (wear_recovery).",
            dur(p.wear_recovery * 60.0)
        ),
    );
    sub(ui, "Earthworks");
    bullet(
        ui,
        format!(
            "With its dig output up, a creature digs earth at its mouth and carries it (up to {} m³ per kg of body, soil_per_kg); its pile output puts it back down. Moving earth costs {} energy per m³ (dig_cost).",
            num(p.soil_per_kg),
            num(p.dig_cost)
        ),
    );
    bullet(
        ui,
        format!(
            "Earth is conserved. Ground can be dug {} m below and piled {} m above where the world made it (dig_depth, pile_height): pits, ponds below sea level, mounds, walls, ramps and dams, but no tunnels.",
            num(p.dig_depth),
            num(p.pile_height)
        ),
    );
    bullet(
        ui,
        format!(
            "Loose earth can't stand steeper than {}° (slump_angle): it slides down until it holds, so holes become bowls and heaps mounds. Dug and piled ground left alone for {} (earth_rest) weathers back toward the land as it was made, halfway in {} (earth_recovery); digging there again starts the wait over.",
            num(p.slump_angle),
            dur(p.earth_rest * 60.0),
            dur(p.earth_recovery * 60.0)
        ),
    );
    bullet(ui, "Creatures start with digging off, so evolution has to find it worth the effort.");
    sub(ui, "Carrying and building");
    bullet(ui, "With its grip on, a creature picks up what's at its mouth: a loose stone or boulder it can lift (up to 80% of its own mass), a plant or meat. With its grip off it sets it down; throwing tosses it forward. Its weight drags on the body while it's carried.");
    bullet(ui, "Stones set down on stones make piles and walls; a plant takes root again where it's set down, so gardens can be made; meat can be cached.");
    bullet(ui, "Creatures sense the nearest stone they could lift and whether they're holding something. Grip and throw start switched off, so building is up to evolution. Stones lie about each new world in patches; the Stones tool scatters more.");
}

fn weather(ui: &mut egui::Ui, p: &SimParams) {
    if p.day_night {
        para(
            ui,
            format!(
                "The sun rises and sets every {} (day_length); nights take about a third of it.",
                dur(p.day_length)
            ),
        );
    } else {
        para(ui, "Day and night are off: it's always late morning.");
    }
    if p.weather {
        bullet(
            ui,
            format!(
                "Clouds, rain and storms come and go about every {} (weather_period). Storminess {} (0 mostly fair, 1 mostly wet).",
                dur(p.weather_period),
                num(p.storminess)
            ),
        );
        bullet(ui, "Rain makes plants grow faster, gives a little water to drink, and fills streams and lakes.");
        bullet(
            ui,
            format!(
                "Wind pushes on creatures with real air drag (wind_force = {}), up to about 20 m/s in a storm.",
                num(p.wind_force)
            ),
        );
        bullet(ui, "Storms bring lightning; the thunder follows after the time sound takes to travel.");
        bullet(ui, "The weather follows the world's clock and seed, so a saved world keeps its sky.");
    } else {
        para(ui, "Weather is off: fair skies forever.");
    }
}

fn voices(ui: &mut egui::Ui, p: &SimParams) {
    para(ui, "Every creature has a voice of its own, set by four genes: pitch, timbre (pure to metallic), rasp and warble. Kin sound alike.");
    bullet(
        ui,
        format!(
            "Calling: when its brain says so, louder or softer and pitched up or down. A full call carries {} m (call_range) and costs {} energy a second (call_cost).",
            num(p.call_range),
            num(p.call_cost)
        ),
    );
    bullet(ui, "Hearing: each creature hears the loudest call where it is: its direction, loudness, pitch, and how much the caller sounds like its own kind.");
    bullet(ui, "Meaning: what calls come to mean (a mating call, a warning, nothing at all) is up to evolution.");
}

fn worlds(ui: &mut egui::Ui, p: &SimParams) {
    sub(ui, "Background worlds");
    para(
        ui,
        format!(
            "{} more worlds evolve unseen on spare CPU cores (parallel_worlds), each with {} of this world's population (background_population). Every {} (migration_interval) their best genomes move between worlds' gene pools, so evolution runs several times faster.",
            p.parallel_worlds,
            pct(p.background_population),
            dur(p.migration_interval)
        ),
    );
    sub(ui, "The zoo");
    bullet(
        ui,
        format!(
            "Keeps different creatures across sessions. Every {} (zoo_interval) each world offers the zoo the best of each kind in its gene pool. One at least {} from every creature there (genetic distance of body and traits; species split at {}) joins as a new kind (zoo_kind_distance); one closer takes the place of the most alike only if it scored better. Past {} entries (zoo_max_entries) the weaker of the two most alike goes to the zoo's trash folder, so every kind keeps its best.",
            dur(p.zoo_interval),
            num(p.zoo_kind_distance),
            num(p.species_threshold),
            p.zoo_max_entries
        ),
    );
    bullet(
        ui,
        format!(
            "A new world starts with {} of its creatures from the zoo (zoo_seed_fraction), in pairs so they can breed, choosing only creatures scored under today's rules.",
            pct(p.zoo_seed_fraction)
        ),
    );
    bullet(ui, "From the Zoo window you can drop copies into this or any world, or place them where you click. Add to zoo in an inspector keeps one by hand (pinned).");
    bullet(ui, "Delete from the zoo takes the selected creature out; Compact keeps only the best few (10 unless you change it) and the pinned ones, after asking. What goes is moved to the zoo's trash folder.");
    bullet(ui, "Scores earned under older rules are marked * and go first when the zoo is full.");
    sub(ui, "Saves");
    para(ui, "A save holds the whole world, physics included, so it resumes mid-stride. F5 and F9 quick save and load; Save / Load lists every saved world. A big world takes gigabytes, and some seconds to write: it runs on meanwhile, and a line at the bottom says when it's done. The world also saves itself whenever a day begins in it, over the last time it did and apart from your saves; if evolve is ever cut off, it asks at the next start whether to go on from there. Closing the window asks before a world that isn't saved is lost.");
    sub(ui, "While you were away");
    para(ui, "Come back to the window after half an hour or more, and a card says what became of the world meanwhile: who was born and died, which species rose or died out, and what records fell. Click a line for the creature or the graph.");
    sub(ui, "Physics on many cores");
    para(
        ui,
        format!(
            "This world's physics is split into {} worlds stepped in parallel (physics_shards). Creatures that might touch are kept in the same one, so they still collide, fight and mate.",
            p.physics_shards
        ),
    );
}

/// The share of creatures from the sky that each source gives: world, zoo, random.
fn sky_share(p: &SimParams) -> [f32; 3] {
    let w = [p.rain_from_world, p.rain_from_zoo, p.rain_from_random].map(|x| x.max(0.0));
    let total: f32 = w.iter().sum();
    if total > 0.0 { w.map(|x| x / total) } else { [0.0, 0.0, 1.0] }
}
