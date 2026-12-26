using System;
using System.Globalization;
using System.IO;
using UnityEngine;

namespace RocketCarRL
{
    /// <summary>
    /// Flies one manoeuvre as fast as the CPU allows, without ML-Agents. The tests and the app's batch mode share it.
    /// Needs Physics.simulationMode set to Script.
    /// </summary>
    public static class ManoeuvreRunner
    {
        public static Manoeuvre Fly(string id, uint seed, RocketCar car, CarFleet fleet,
            float dt = 0.02f, int decisionPeriod = 3, StreamWriter telemetry = null, Action<Manoeuvre> afterStep = null)
        {
            Manoeuvre m = Manoeuvre.Create(id);
            m.Begin(seed, car, dt * decisionPeriod);
            var actions = new float[Act.Count];
            telemetry?.WriteLine("time,phase,x,y,z,vx,vy,vz,up_y,roll_deg,pitch_deg,wheels,impact,"
                + "throttle,steer,front_left,front_right,rear_left,rear_right,main,yaw");

            for (int step = 0; !m.Finished; step++)
            {
                fleet.SenseWheels();
                m.Judge(car, dt);
                if (step % decisionPeriod == 0)
                {
                    m.Decide(car.State, actions);
                    car.Command = CarCommand.FromActions(actions);
                }
                if (telemetry != null) Log(telemetry, m, car);
                fleet.ApplyForces(dt);
                Physics.Simulate(dt);
                afterStep?.Invoke(m);
            }
            return m;
        }

        static void Log(StreamWriter w, Manoeuvre m, RocketCar car)
        {
            CarState s = car.State;
            CarCommand c = car.Command;
            float pitch = Mathf.Asin(Mathf.Clamp(s.Forward.y, -1f, 1f)) * Mathf.Rad2Deg;
            w.WriteLine(string.Join(",", m.Elapsed.ToString("0.000", CultureInfo.InvariantCulture), m.Phase,
                F(s.Position.x), F(s.Position.y), F(s.Position.z), F(s.Velocity.x), F(s.Velocity.y), F(s.Velocity.z),
                F(s.Up.y), F(m.Roll * Mathf.Rad2Deg), F(pitch), s.WheelsTouching.ToString(), F(car.HardestImpact),
                F(c.Throttle), F(c.Steer), F(c.FrontLeft), F(c.FrontRight), F(c.RearLeft), F(c.RearRight), F(c.Main), F(c.Yaw)));
        }

        static string F(float v) => v.ToString("0.####", CultureInfo.InvariantCulture);
    }
}
