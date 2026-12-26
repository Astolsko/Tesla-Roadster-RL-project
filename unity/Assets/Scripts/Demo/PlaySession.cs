using System.Collections;
using System.IO;
using System.Linq;
using System.Text;
using UnityEngine;

namespace RocketCarRL
{
    /// <summary>
    /// The app when a person uses it: driving any level by hand, watching the scripted autopilot, or watching a crowd of
    /// cars with a trained brain, from any angle.
    /// </summary>
    public sealed class PlaySession : MonoBehaviour
    {
        public Simulation Simulation;
        public ViewCamera Camera;

        const string DriveHelp =
            "W S\tdrive, brake, reverse\n" +
            "A D\tsteer, and turn in the air\n" +
            "Space\tfour corner thrusters\n" +
            "Arrows\ttilt and roll in the air\n" +
            "Shift\trear thruster\n" +
            "F\thold height, on or off\n" +
            "T\tflight assist, on or off\n" +
            "R\tnew start\n" +
            "\n";

        const string CameraHelp =
            "Drag\tlook around\n" +
            "Scroll\tcloser or further away\n" +
            "C\tnext camera view\n" +
            "V\tfly the camera freely\n" +
            "B\tcamera back behind the car\n" +
            "\n";

        const string FreeHelp =
            "W S\tfly forwards, backwards\n" +
            "A D\tfly left, right\n" +
            "Q E\tfly down, up\n" +
            "Shift\tfaster\n" +
            "Drag\tlook around\n" +
            "V\tback to the car\n" +
            "\n";

        const string CrowdHelp =
            "[ ]\tless or more training\n" +
            "Tab\tfollow the leading car\n" +
            "R\tnext wave now\n" +
            "\n";

        const string ChaseHelp =
            "Mouse\tthe car goes where it points\n" +
            "[ ]\tless or more training\n" +
            "Tab\tfollow the car with the camera\n" +
            "\n";

        const string ShortHelp = "\nDrag\tlook around\nO\twhat the car sees\nM\tback to driving\nH\tmore keys";

        const string MoreHelp =
            "N\twatch the autopilot\n" +
            "M\twatch many trained cars\n" +
            "J\twatch one trained car\n" +
            "G\ta trained car follows the mouse\n" +
            "O\trays, inputs and outputs\n" +
            "P\tpause\n" +
            "H\thide this list\n" +
            "Esc\tquit";

        const string NoBrain = "No trained brain for", HowToTrain = "How to train one: docs/training.md";

        /// <summary>The key for each of Level.Ids, in that order.</summary>
        public const string LevelKeys = "123=4567890-";
        static readonly string[] MenuEntries = Level.Ids.Select((id, i) => $"{LevelKeys[i]}\t{Level.Create(id).Title}").ToArray();

        readonly KeyboardDriver keyboard = new();
        Hud hud;
        EnvArgs args;
        Crowd crowd;
        BrainLibrary brains;
        string message = "";
        float messageUntil, handBackAt, lookForBrainsAt;
        uint demonstration;
        bool showHelp = true, showAllCrowdKeys, autopilot, followLeader, dragging, chasing;
        SensorOverlay overlay;                        // null while it is off
        readonly float[] seen = new float[Observations.Size];
        Vector3 lastMouse;

        public void Begin(EnvArgs launchArgs)
        {
            args = launchArgs;
            args.Cars = 1;
            args.Seed ??= (uint)Random.Range(1, int.MaxValue / 2);
            hud = new Hud();
            keyboard.Pressed = key => !Camera.Free && Input.GetKey(key);    // the same keys fly the free camera
            if (args.Chase) ChaseMouse();
            else if (args.Crowd) ShowCrowd(args.CrowdSize > 0 ? args.CrowdSize : Crowd.Usual);
            else Drive(args.Level);
            if (args.Overlay) ToggleOverlay();
            if (args.Watch != null) Demonstrate(args.Watch);
            if (args.View == "Still") StandBeside();
            else if (args.View != null)
            {
                if (brains != null) FollowLeader();
                Camera.Show(System.Enum.Parse<CameraView>(args.View));
                Camera.Snap();
            }
            if (args.Screenshot != null)
            {
                QualitySettings.vSyncCount = 0;   // a sleeping display never ticks, which would hang an unattended check
                StartCoroutine(TakeScreenshot());
            }
            if (args.Record != null) StartCoroutine(FilmCrowd());
        }

        // ---- what to do

        void Load(bool together = false)
        {
            Simulation.Load(args, true, together);
            Camera.Loops = Simulation.Arena.Level.Loops;
        }

        void Drive(string level)
        {
            LeaveCrowd();
            autopilot = false;
            args.Level = level;
            args.Cars = 1;
            Load();
            Simulation.Lead.Driver = keyboard;
            Simulation.Lead.Finished += ShowOutcome;
            Camera.Show(CameraView.Chase);
            Camera.Follow(Simulation.Lead.transform);
        }

        void NewStart()
        {
            handBackAt = 0f;
            if (chasing)
            {
                Simulation.Lead.EndEpisode();
                return;
            }
            if (crowd != null) crowd.Reset();
            else if (Simulation.Watching != null) Simulation.StopWatching(keyboard);
            else Simulation.Lead.EndEpisode();
            if (crowd == null) Camera.Snap();
        }

        /// <summary>The autopilot for this level, on or off. On the practice ground it shows one manoeuvre after the other.</summary>
        void ToggleAutopilot()
        {
            if (brains != null) Drive(args.Level);
            if (args.Level == ProvingGround.LevelId)
            {
                Demonstrate(Manoeuvre.Ids[demonstration % Manoeuvre.Ids.Length]);
                return;
            }
            if (autopilot)
            {
                Drive(args.Level);
                return;
            }
            IDriver pilot = Pilots.For(Simulation.Arena, Simulation.Lead.Episode);
            if (pilot == null)
            {
                Say("There is no autopilot for this level yet");
                return;
            }
            autopilot = true;
            Simulation.Lead.Driver = pilot;
            Simulation.Lead.EndEpisode();
            Camera.Show(CameraView.Chase, ViewCamera.ThreeQuarter);
            Camera.Snap();
        }

        void Demonstrate(string manoeuvre)
        {
            handBackAt = 0f;
            if (args.Level != ProvingGround.LevelId || brains != null) Drive(ProvingGround.LevelId);
            Simulation.Watch(manoeuvre, ++demonstration);
            Camera.Show(CameraView.Chase, ViewCamera.ThreeQuarter);
            Camera.Snap();
        }

        /// <summary>
        /// A trained car on the open platform of the first level, whose goal is wherever the mouse points. It was never trained on a goal that moves, but it only ever
        /// sees where the goal is now.
        /// </summary>
        void ChaseMouse()
        {
            string folder = args.Level == LevelDrive.LevelId ? args.Brains : null;
            LeaveCrowd();
            var library = new BrainLibrary(LevelDrive.LevelId, folder);
            if (library.Brain == null)
            {
                library.Dispose();
                Say($"{NoBrain} the first level yet.\n{HowToTrain}", 8f);
                if (Simulation.Arena == null) Drive(args.Level);
                return;
            }
            brains = library;
            (autopilot, chasing) = (false, true);
            (args.Level, args.Cars) = (LevelDrive.LevelId, 1);
            Load();
            Simulation.Brain = brains.Brain;
            Simulation.Lead.Episode.Endless = true;
            Simulation.Lead.Finished += ShowOutcome;
            Overlook();
        }

        /// <summary>Puts the goal on the floor below the mouse, but not so close to the edge that the car would fall off.</summary>
        void PointGoal()
        {
            Vector3 mouse = args.Pointer is { } fixedPlace ? new Vector3(fixedPlace.x * Screen.width, fixedPlace.y * Screen.height) : Input.mousePosition;
            if (dragging || Time.timeScale == 0f) return;
            Ray ray = Camera.GetComponent<Camera>().ScreenPointToRay(mouse);
            if (ray.direction.y > -0.02f) return;    // at the sky
            Vector3 at = ray.GetPoint(-ray.origin.y / ray.direction.y);
            Vector2 room = Simulation.Arena.Level.PlatformHalfSize - 3f * Vector2.one;
            Simulation.Lead.Episode.MoveGoal(new Vector3(Mathf.Clamp(at.x, -room.x, room.x), 0f, Mathf.Clamp(at.z, -room.y, room.y)));
        }

        /// <summary>The car that the camera is about: the one a person drives or, in a crowd, the one in front.</summary>
        RocketCarAgent InView => crowd?.Leader ?? Simulation.Lead;

        void ToggleOverlay()
        {
            if (overlay != null)
            {
                Destroy(overlay.gameObject);
                overlay = null;
                return;
            }
            overlay = SensorOverlay.Create(Simulation.Materials);
            showHelp = false;
            if (crowd != null && !followLeader) FollowLeader();    // from above, the rays are too thin to see
        }

        void ShowCrowd(int cars)
        {
            LeaveCrowd();
            var library = new BrainLibrary(args.Level, args.Brains);
            if (library.Brain == null)
            {
                library.Dispose();
                Say($"{NoBrain} this level yet.\n{HowToTrain}", 8f);
                if (Simulation.Arena == null) Drive(args.Level);
                return;
            }
            brains = library;
            autopilot = false;
            args.Cars = cars;
            Load(together: true);
            Simulation.Brain = brains.Brain;
            crowd = new Crowd(Simulation) { LastWave = args.Waves };
            crowd.Reset();
            if (cars == 1 || overlay != null) FollowLeader(); else Overlook();
        }

        /// <summary>Puts away the trained brains, whether they drove one car or many.</summary>
        void LeaveCrowd()
        {
            chasing = false;
            if (brains == null) return;
            crowd = null;
            followLeader = false;
            Simulation.Unload();
            brains.Dispose();
            brains = null;
        }

        void Overlook()
        {
            followLeader = false;
            Level level = Simulation.Arena.Level;
            if (level.Overview is { } view) Camera.Overlook(view.at, view.yaw, view.pitch, view.distance);
            else Camera.Overlook(Vector3.zero, level.PlatformHalfSize);
        }

        /// <summary>
        /// The camera stands still beside the middle of the platform, where walls are seen from their end and hide nothing, and sees the whole way
        /// from the start to the last goal. For pictures that show one car at several moments.
        /// </summary>
        void StandBeside()
        {
            EpisodeFacts way = Simulation.Lead.Episode.Facts;
            float half = Mathf.Max(Mathf.Abs(way.Start.z), Mathf.Abs(way.FinalGoal.Point.z)) + 4f, nearest = Mathf.Max(way.Start.x, way.FinalGoal.Point.x);
            followLeader = false;
            Camera.Overlook(new Vector3(nearest, 4f, 0f), -90f, 6f, half / (Mathf.Tan(0.5f * ViewCamera.PlainFov * Mathf.Deg2Rad) * 16f / 9f));
        }

        void ShowOutcome(RocketCarAgent agent) => Say(agent.Episode.Outcome switch
        {
            Outcome.Success => $"Done in {agent.Episode.Elapsed:0.0} s",
            Outcome.Fall => "Fell off or flew too far",
            Outcome.Crash => $"Crashed: the body hit something at {agent.Car.HardestImpact:0.0} m/s",
            Outcome.Flipped => "On its back for 2 seconds",
            _ => "Out of time",
        });

        void Say(string text, float seconds = 3f)
        {
            message = text;
            messageUntil = Time.unscaledTime + seconds;
        }

        // ---- every frame

        void Update()
        {
            if (args == null) return;
            ReadKeys();
            ReadMouse();
            if (brains != null) LookForBrains();
            if (crowd != null) UpdateCrowd();
            if (chasing) PointGoal();
            UpdateDemonstration();
        }

        void ReadKeys()
        {
            if (Input.GetKeyDown(KeyCode.Escape)) Application.Quit();
            if (Input.GetKeyDown(KeyCode.H))
            {
                // A crowd fills the whole view, so its key list starts short: short, all, none.
                bool more = crowd != null && showHelp && !showAllCrowdKeys;
                showHelp = more || !showHelp;
                showAllCrowdKeys = more;
            }
            if (Input.GetKeyDown(KeyCode.F)) keyboard.HoverHold = !keyboard.HoverHold;
            if (Input.GetKeyDown(KeyCode.T)) keyboard.Assist = !keyboard.Assist;
            if (Input.GetKeyDown(KeyCode.P)) Time.timeScale = Time.timeScale == 0f ? 1f : 0f;
            for (int i = 0; i < LevelKeys.Length; i++)
                if (Input.GetKeyDown((KeyCode)LevelKeys[i])) Drive(Level.Ids[i]);     // Unity numbers these keys as ASCII does
            if (Input.GetKeyDown(KeyCode.N)) ToggleAutopilot();
            if (Input.GetKeyDown(KeyCode.M)) { if (crowd == null || args.Cars == 1) ShowCrowd(args.CrowdSize > 1 ? args.CrowdSize : Crowd.Usual); else Drive(args.Level); }
            if (Input.GetKeyDown(KeyCode.J)) { if (crowd == null || args.Cars > 1) ShowCrowd(1); else Drive(args.Level); }
            if (Input.GetKeyDown(KeyCode.G)) { if (!chasing) ChaseMouse(); else Drive(args.Level); }
            if (Input.GetKeyDown(KeyCode.O)) ToggleOverlay();
            if (Input.GetKeyDown(KeyCode.R)) NewStart();
            if (Input.GetKeyDown(KeyCode.C)) { if (brains != null && !followLeader) FollowLeader(); Camera.ShowNext(); }
            if (Input.GetKeyDown(KeyCode.V)) Camera.ToggleFree();
            if (Input.GetKeyDown(KeyCode.B)) { if (crowd != null || chasing) Overlook(); else { Camera.Show(CameraView.Chase); Camera.Snap(); } }
            if (brains == null) return;
            if (Input.GetKeyDown(KeyCode.Tab)) { if (followLeader) Overlook(); else FollowLeader(); }
            int step = (Input.GetKeyDown(KeyCode.RightBracket) ? 1 : 0) - (Input.GetKeyDown(KeyCode.LeftBracket) ? 1 : 0);
            if (step != 0 && brains.Step(step)) UseBrain();
        }

        void ReadMouse()
        {
            bool pressed = Input.GetMouseButtonDown(0) || Input.GetMouseButtonDown(1) || Input.GetMouseButtonDown(2);
            if (pressed && showHelp && hud.MenuAt(Input.mousePosition) is { } entry) Drive(Level.Ids[entry]);
            else if (pressed) dragging = true;
            if (!Input.GetMouseButton(0) && !Input.GetMouseButton(1) && !Input.GetMouseButton(2)) dragging = false;

            float Axis(KeyCode negative, KeyCode positive) => (Input.GetKey(positive) ? 1f : 0f) - (Input.GetKey(negative) ? 1f : 0f);
            Vector3 mouse = Input.mousePosition;
            Camera.Steer(new CameraInput
            {
                Drag = dragging && !pressed ? (Vector2)(mouse - lastMouse) / Screen.height : Vector2.zero,
                Zoom = Input.mouseScrollDelta.y,
                Fly = new Vector3(Axis(KeyCode.A, KeyCode.D), Axis(KeyCode.Q, KeyCode.E), Axis(KeyCode.S, KeyCode.W)),
                Fast = Input.GetKey(KeyCode.LeftShift),
            }, Time.unscaledDeltaTime);
            lastMouse = mouse;
        }

        void UpdateDemonstration()
        {
            if (Simulation.Watching is not { Finished: true } watching) return;
            if (handBackAt == 0f)
            {
                handBackAt = Time.time + 2f;
                Say(watching.Passed ? $"{watching.Title}: passed in {watching.Elapsed:0.0} s" : $"{watching.Title}: failed, {watching.Failure}", 4f);
            }
            else if (Time.time > handBackAt) NewStart();
        }

        void UpdateCrowd()
        {
            bool newWave = crowd.Advance(Time.time);
            if (followLeader && crowd.Leader is { } leader && leader.transform != Camera.Target) Camera.Follow(leader.transform, glide: !newWave);
        }

        /// <summary>A run that is still training saves new ones.</summary>
        void LookForBrains()
        {
            if (Time.unscaledTime <= lookForBrainsAt) return;
            lookForBrainsAt = Time.unscaledTime + 3f;
            if (brains.Refresh()) UseBrain();
        }

        void FollowLeader()
        {
            followLeader = true;
            Camera.Show(CameraView.Chase);
            Camera.Follow(InView.transform);
        }

        void UseBrain()
        {
            Simulation.Brain = brains.Brain;
            crowd?.Reset();
        }

        void LateUpdate()
        {
            if (args == null) return;
            Camera.Advance(Time.captureFramerate > 0 ? Time.captureDeltaTime : Time.unscaledDeltaTime);    // in a film by the film's clock
            if (overlay != null) overlay.Show(InView, Simulation.Rays);
        }

        // ---- on screen

        void OnGUI()
        {
            if (args == null || !args.Panels || Event.current.type != EventType.Repaint) return;
            hud.Begin();
            if (crowd != null) DescribeCrowd(); else DescribeCar();
            if (overlay != null)
            {
                if (!showHelp)      // the key list needs the same corner
                {
                    InView.Observe(seen);
                    hud.Senses(seen, InView.Car.Command);
                }
                if (crowd != null && crowd.Cars == 1) hud.Instruments(InView.Car, keyboard, false);
            }
            if (showHelp)
            {
                hud.Help(crowd != null && !showAllCrowdKeys && !Camera.Free ? CrowdHelp.TrimEnd('\n') + ShortHelp
                    : (Camera.Free ? FreeHelp : chasing ? ChaseHelp + CameraHelp.Replace("behind the car", "to the overview") : crowd != null ? CrowdHelp + CameraHelp.Replace("behind the car", "to the overview") : DriveHelp + CameraHelp) + MoreHelp);
                hud.Menu(MenuEntries, System.Array.IndexOf(Level.Ids, args.Level));
            }
            if (Time.timeScale == 0f) hud.Message("Paused. Look around, or press P to go on");
            else if (Time.unscaledTime < messageUntil) hud.Message(message);
        }

        void DescribeCar()
        {
            RocketCarAgent lead = Simulation.Lead;
            Level level = Simulation.Arena.Level;
            Episode episode = lead.Episode;
            if (Simulation.Watching is { } watching)
                hud.Title($"Autopilot: {watching.Title}", $"{watching.Elapsed:0.0} s, {watching.Phase}\nTo pass: {watching.PassMark}");
            else if (level is ProvingGround) hud.Title(level.Title, level.Task);
            else if (chasing) hud.Title("The car follows your mouse", $"Drive's brain {brains.Age}\nBrain {brains.Number} of {brains.Count}, run {brains.Run}");
            else
            {
                string next = episode.Stages == 1 ? "" : $"Step {Mathf.Min(episode.Stage + 1, episode.Stages)} of {episode.Stages}{(level is LevelCourse ? ", " + LevelCourse.Stages[Mathf.Min(episode.Stage, episode.Stages - 1)].ToLowerInvariant() : "")}. ";
                Vector3 toGoal = episode.Goal.TargetFrom(lead.Car.Body.position) - lead.Car.Body.position;
                hud.Title($"{(autopilot ? "Autopilot: " : "")}{level.Title}", $"{level.Task}\n{next}{toGoal.magnitude:0} m to go, {Mathf.Max(0f, level.TimeLimit - episode.Elapsed):0} s left");
                hud.Pointer(Vector3.SignedAngle(Flat(Camera.transform.forward), Flat(toGoal), Vector3.up));
            }
            hud.Instruments(lead.Car, keyboard, Simulation.Watching == null && !autopilot && !chasing);
        }

        void DescribeCrowd()
        {
            Level level = Simulation.Arena.Level;
            hud.Title(crowd.Cars == 1 ? "One trained car" : $"{crowd.Cars} cars, one brain", $"{level.Title}, {brains.Age}\nBrain {brains.Number} of {brains.Count}, run {brains.Run}");
            if (crowd.Cars > 1 || overlay == null) hud.CrowdStats(crowd, crowd.Cars, level.Parts);
        }

        static Vector3 Flat(Vector3 v) => Vector3.ProjectOnPlane(v, Vector3.up);

        /// <summary>
        /// Lets a script check the real window: --screenshot file.png --after seconds. With --panels 0 it is a picture of the scene alone,
        /// always in the same size, and works without a window (-batchmode).
        /// </summary>
        IEnumerator TakeScreenshot()
        {
            yield return new WaitForSeconds(args.After);
            if (crowd != null) Debug.Log($"CROWD reached={crowd.Reached} failed={crowd.Failed} cars={Simulation.Agents.Count} wave={crowd.Wave}");
            if (args.Panels) ScreenCapture.CaptureScreenshot(args.Screenshot);
            else FrameRecorder.Save(Camera.GetComponent<Camera>(), args.Screenshot, args.Width);
            yield return new WaitForSeconds(0.5f);
            Application.Quit();
        }

        /// <summary>
        /// Films a crowd: --crowd 1 --waves 1 --panels 0 --record folder --fps 25 --after seconds, or until a second after the last car of the last wave is done.
        /// Every picture moves the game on by exactly 1/fps s, however long it takes to draw, so the film runs at real speed.
        /// crowd.csv says how many cars had made it in each picture, and on the course how many had got past each obstacle; and for the first car how far it
        /// had turned over sideways, where it was in the picture and how many goals it had reached.
        /// </summary>
        IEnumerator FilmCrowd()
        {
            if (crowd == null) throw new System.ArgumentException("--record films a crowd (--crowd 1) or a manoeuvre (--manoeuvre)");
            QualitySettings.vSyncCount = 0;
            Time.captureFramerate = args.Fps;
            var parts = Simulation.Arena.Level.Parts;
            var rows = new StringBuilder("picture,seconds,wave,reached,failed,cars,first_roll,first_x,first_y,first_stage" + string.Concat(parts.Select(p => $",past_{p.name}")) + "\n");
            using (var recorder = new FrameRecorder(Camera.GetComponent<Camera>(), args.Record, args.Width))
            {
                int length = Mathf.RoundToInt(args.After * args.Fps), doneAt = length;
                for (int i = 0; i < Mathf.Min(length, doneAt + args.Fps); i++)
                {
                    yield return null;
                    recorder.Capture();
                    CarState first = Simulation.Lead.Car.State;
                    Vector2 spot = recorder.Locate(Simulation.Lead.transform.position);
                    rows.Append(System.FormattableString.Invariant($"{i},{(i + 1f) / args.Fps:0.00},{crowd.Wave},{crowd.Reached},{crowd.Failed},{Simulation.Agents.Count},")
                        + System.FormattableString.Invariant($"{Mathf.Atan2(first.Right.y, first.Up.y) * Mathf.Rad2Deg:0.0},{spot.x:0.0000},{spot.y:0.0000},{Simulation.Lead.Episode.Stage}")
                        + string.Concat(parts.Select(p => $",{crowd.Passed[p.goal]}")) + "\n");
                    if (doneAt == length && crowd.Wave == Mathf.Max(1, crowd.LastWave) && crowd.Reached + crowd.Failed == Simulation.Agents.Count) doneAt = i;
                }
            }
            File.WriteAllText(Path.Combine(args.Record, "crowd.csv"), rows.ToString());
            Application.Quit();
        }

        void OnDestroy() => brains?.Dispose();
    }
}
