using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using Unity.Burst;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;

namespace RocketCarRL
{
    /// <summary>
    /// A trained policy that runs inside the app, for a whole crowd of cars at once. It reads the .onnx files that
    /// ML-Agents writes while training, so any checkpoint can be watched without Python. Only the network this project
    /// trains is understood: normalised inputs, a few fully connected layers and the mean of each action.
    /// Official results come from the Python evaluation, which runs the same files in onnxruntime; a test compares the two.
    /// </summary>
    public sealed class Brain : IDisposable
    {
        public readonly string Name;
        NativeArray<float> mean, scale, weights;    // weights: for each layer its matrix by rows, then its bias
        NativeArray<int2> layers;                   // inputs and outputs of each layer
        NativeArray<float> inputs, outputs;

        Brain(string name, float[] mean, float[] deviation, List<(float[] matrix, float[] bias)> stack)
        {
            Name = name;
            this.mean = new NativeArray<float>(mean, Allocator.Persistent);
            scale = new NativeArray<float>(deviation.Select(d => 1f / d).ToArray(), Allocator.Persistent);
            weights = new NativeArray<float>(stack.SelectMany(l => l.matrix.Concat(l.bias)).ToArray(), Allocator.Persistent);
            layers = new NativeArray<int2>(stack.Select(l => new int2(l.matrix.Length / l.bias.Length, l.bias.Length)).ToArray(), Allocator.Persistent);
        }

        /// <summary>One row of observations per car; Think fills one row of actions per car.</summary>
        public Span<float> Input(int car) => inputs.AsSpan().Slice(car * Observations.Size, Observations.Size);
        public ReadOnlySpan<float> Output(int car) => outputs.AsReadOnlySpan().Slice(car * Act.Count, Act.Count);

        public void Resize(int cars)
        {
            if (inputs.IsCreated && inputs.Length == cars * Observations.Size) return;
            if (inputs.IsCreated) inputs.Dispose();
            if (outputs.IsCreated) outputs.Dispose();
            inputs = new NativeArray<float>(cars * Observations.Size, Allocator.Persistent);
            outputs = new NativeArray<float>(cars * Act.Count, Allocator.Persistent);
        }

        public void Think() => new Pass { Mean = mean, Scale = scale, Weights = weights, Layers = layers, Inputs = inputs, Outputs = outputs }
            .Schedule(inputs.Length / Observations.Size, 4).Complete();

        [BurstCompile(FloatMode = FloatMode.Fast)]
        struct Pass : IJobParallelFor
        {
            [ReadOnly] public NativeArray<float> Mean, Scale, Weights, Inputs;
            [ReadOnly] public NativeArray<int2> Layers;
            [NativeDisableParallelForRestriction] public NativeArray<float> Outputs;

            public void Execute(int car)
            {
                var x = new NativeArray<float>(Widest(), Allocator.Temp);
                var y = new NativeArray<float>(x.Length, Allocator.Temp);
                for (int i = 0; i < Mean.Length; i++) x[i] = math.clamp((Inputs[car * Mean.Length + i] - Mean[i]) * Scale[i], -5f, 5f);
                int at = 0;
                for (int l = 0; l < Layers.Length; l++)
                {
                    int ins = Layers[l].x, outs = Layers[l].y;
                    for (int o = 0; o < outs; o++)
                    {
                        float sum = Weights[at + ins * outs + o];
                        for (int i = 0; i < ins; i++) sum += Weights[at + o * ins + i] * x[i];
                        y[o] = l < Layers.Length - 1 ? sum / (1f + math.exp(-sum)) : sum;    // swish between layers
                    }
                    at += ins * outs + outs;
                    (x, y) = (y, x);
                }
                int actions = Layers[^1].y;
                for (int o = 0; o < actions; o++) Outputs[car * actions + o] = math.clamp(x[o], -3f, 3f) / 3f;
            }

            int Widest()
            {
                int widest = Mean.Length;
                for (int l = 0; l < Layers.Length; l++) widest = math.max(widest, Layers[l].y);
                return widest;
            }
        }

        public void Dispose()
        {
            foreach (NativeArray<float> array in new[] { mean, scale, weights, inputs, outputs })
                if (array.IsCreated) array.Dispose();
            if (layers.IsCreated) layers.Dispose();
        }

        // ---- reading .onnx

        public static Brain Load(string path)
        {
            Dictionary<string, float[]> tensors = ReadTensors(File.ReadAllBytes(path));
            float[] Get(string name) => tensors.TryGetValue(name, out float[] t) ? t : throw new InvalidDataException($"{path} has no '{name}': it is not a brain of this project");
            const string body = "network_body.", mu = "action_model._continuous_distribution.mu.";
            float[] mean = Get(body + "observation_encoder.processors.0.normalizer.running_mean");
            // The exporter folds the standard deviation into a constant whose name ends in a changing number.
            float[] deviation = tensors.FirstOrDefault(t => t.Key.StartsWith("onnx::Div") && t.Value.Length == mean.Length).Value
                ?? throw new InvalidDataException($"{path} has no input scaling");
            var stack = new List<(float[], float[])>();
            for (int i = 0; tensors.ContainsKey($"{body}_body_endoder.seq_layers.{i}.weight"); i += 2)    // the misspelling is ML-Agents' own
                stack.Add((Get($"{body}_body_endoder.seq_layers.{i}.weight"), Get($"{body}_body_endoder.seq_layers.{i}.bias")));
            stack.Add((Get(mu + "weight"), Get(mu + "bias")));
            if (mean.Length != Observations.Size || stack[^1].Item2.Length != Act.Count)
                throw new InvalidDataException($"{path} takes {mean.Length} observations and gives {stack[^1].Item2.Length} actions, not {Observations.Size} and {Act.Count}");
            return new Brain(Path.GetFileNameWithoutExtension(path), mean, deviation, stack);
        }

        /// <summary>
        /// Pulls the weight tensors out of an ONNX file. ONNX is a protobuf message: field 7 of the model is the graph. Field 5 of the graph is
        /// a tensor, with its name in field 8 and its raw floats in field 9. Field 1 of the graph is an operation, with its inputs in field 1,
        /// its outputs in field 2 and its kind in field 4. Equal tensors are stored only once, and an "Identity" operation names each copy: a
        /// brand-new brain, whose biases are all zero, has some.
        /// </summary>
        static Dictionary<string, float[]> ReadTensors(byte[] file)
        {
            string Text((int field, int start, int length) part) => Encoding.UTF8.GetString(file, part.start, part.length);
            var tensors = new Dictionary<string, float[]>();
            var copies = new List<(string of, string name)>();
            foreach ((int field, int start, int length) graph in Fields(file, 0, file.Length))
            {
                if (graph.field != 7) continue;
                foreach ((int field, int start, int length) item in Fields(file, graph.start, graph.length))
                {
                    if (item.field == 5)
                    {
                        string name = null;
                        float[] values = null;
                        foreach ((int field, int start, int length) part in Fields(file, item.start, item.length))
                        {
                            if (part.field == 8) name = Text(part);
                            if (part.field != 9 || part.length % 4 != 0) continue;
                            values = new float[part.length / 4];
                            Buffer.BlockCopy(file, part.start, values, 0, part.length);
                        }
                        if (name != null && values != null) tensors[name] = values;
                    }
                    else if (item.field == 1)
                    {
                        string input = null, output = null, kind = null;
                        foreach ((int field, int start, int length) part in Fields(file, item.start, item.length))
                        {
                            if (part.field == 1) input = Text(part);
                            if (part.field == 2) output = Text(part);
                            if (part.field == 4) kind = Text(part);
                        }
                        if (kind == "Identity") copies.Add((input, output));
                    }
                }
            }
            foreach ((string of, string name) in copies)
                if (tensors.TryGetValue(of, out float[] values)) tensors[name] = values;
            return tensors;
        }

        /// <summary>The length-delimited fields of one protobuf message. Numbers are skipped.</summary>
        static IEnumerable<(int field, int start, int length)> Fields(byte[] data, int at, int length)
        {
            int end = at + length;
            ulong Number()
            {
                ulong value = 0;
                for (int shift = 0; ; shift += 7)
                {
                    byte b = data[at++];
                    value |= (ulong)(b & 127) << shift;
                    if (b < 128) return value;
                }
            }
            while (at < end)
            {
                ulong key = Number();
                switch (key & 7)
                {
                    case 0: Number(); break;
                    case 1: at += 8; break;
                    case 5: at += 4; break;
                    case 2:
                        int size = (int)Number();
                        yield return ((int)(key >> 3), at, size);
                        at += size;
                        break;
                    default: throw new InvalidDataException("not an ONNX file");
                }
            }
        }
    }
}
