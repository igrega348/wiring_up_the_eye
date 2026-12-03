# Wiring up the eye

An interactive toy model of how **spontaneous retinal waves** can wire up a topographic map in the visual cortex before the eye ever sees light.

![Dashboard after development](docs/screenshot.png)

Open `index.html` in a browser (no build step, no dependencies) and press **Play**.

## The model

- **Two grids.** A retina (N×N) and a cortex (N×N). Every cortex cell receives one wire from one retina cell. At the start the wiring is a random permutation, so an image on the retina arrives in the cortex as noise.
- **Retinal waves.** Expanding rings of activity start at random points and sweep across the retina, as they do in the developing eye. Neighbouring retina cells fire at nearly the same time; distant ones rarely do.
- **Hebbian correlation.** Each input keeps a decaying trace of its recent activity. The model accumulates how strongly every pair of inputs is co-active (an exponential moving average), which is information that cortex cells could measure.
- **Wire swaps ("fire together, wire together").** Pick two cortex cells and ask whether exchanging their wires would make each one's input correlate better with its cortical neighbours' inputs. If yes, swap. If no, swap only occasionally (simulated annealing).
- **Critical period.** The cortical neighbourhood used for comparison starts wide (coarse order), and both it and the swap noise shrink over time (fine order).
- **Molecular gradient cue (optional).** A weak bias toward the correct position, standing in for ephrin-like chemical gradients. Activity alone defines the map only up to rotation and mirroring, and can leave twists; the cue fixes orientation.

## Things to try

- **Random noise** instead of waves: the same amount of activity but no spatial correlation. Nothing gets wired, similar to experiments where waves are blocked.
- Turn off the **gradient cue** and rescramble a few times: the map often ends up mirrored, rotated or twisted.
- Turn off **plasticity** halfway through to freeze a partially wired map.
- Upload your own **test image**.

## Files

- `sim.js`: the simulation (no DOM; also runs in Node).
- `index.html`: the dashboard.

This is a cartoon for intuition, not a biophysical model: real axons don't literally swap targets one for one, and the real map is refined by axon branches growing and being pruned.
