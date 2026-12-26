using System;
using System.IO;
using NUnit.Framework;
using UnityEngine;

namespace RocketCarRL.Tests
{
    /// <summary>
    /// The crowd view runs brains with a small reader of its own. It has to give the answers of onnxruntime, which the official results come from.
    /// The fixture is made by python/tests/make_brain_fixture.py.
    /// </summary>
    public sealed class BrainTests
    {
        [Serializable]
        sealed class Answers { public float[] inputs, outputs, newOutputs; }

        static string Fixture(string name) => Path.Combine(Application.dataPath, "Tests", "EditMode", "Fixtures", name);

        /// <summary>A brand-new brain is stored differently: its biases are all zero, and equal arrays are written only once.</summary>
        [Test]
        public void GivesTheAnswersOfOnnxruntime([Values] bool brandNew)
        {
            var expected = JsonUtility.FromJson<Answers>(File.ReadAllText(Fixture("brain_answers.json")));
            float[] rightAnswers = brandNew ? expected.newOutputs : expected.outputs;
            int cars = expected.inputs.Length / Observations.Size;
            Assert.AreEqual(40, cars);
            using Brain brain = Brain.Load(Fixture(brandNew ? "new_brain.onnx.bytes" : "brain.onnx.bytes"));
            brain.Resize(cars);
            for (int car = 0; car < cars; car++) expected.inputs.AsSpan(car * Observations.Size, Observations.Size).CopyTo(brain.Input(car));
            brain.Think();
            float worst = 0f, least = 1f, most = -1f;
            for (int car = 0; car < cars; car++)
                for (int a = 0; a < Act.Count; a++)
                {
                    float answer = brain.Output(car)[a], right = rightAnswers[car * Act.Count + a];
                    worst = Mathf.Max(worst, Mathf.Abs(answer - right));
                    least = Mathf.Min(least, right);
                    most = Mathf.Max(most, right);
                }
            TestContext.WriteLine($"MEASURED largest difference from onnxruntime over {cars * Act.Count} actions: {worst:0.0000000}");
            Assert.Less(worst, 1e-4f);
            if (brandNew) Assert.Greater(most - least, 0.01f);
            else Assert.IsTrue(least < -0.9f && most > 0.9f, "the answers must cover the whole range, or the comparison proves little");
        }

        [Test]
        public void RefusesAFileThatIsNotABrain()
        {
            string path = Path.GetTempFileName();
            try
            {
                File.WriteAllBytes(path, new byte[] { 0x3a, 0x00 });     // an ONNX model with an empty graph
                Assert.Throws<InvalidDataException>(() => Brain.Load(path));
            }
            finally { File.Delete(path); }
        }
    }
}
