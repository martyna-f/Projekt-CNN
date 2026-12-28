using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace Projekt___testowanie_i_optymalizacja.Models
{
    public class VGG16 : Module<Tensor, Tensor>
    {
        private readonly Module<Tensor, Tensor> features;
        private readonly Module<Tensor, Tensor> classifier;

        public VGG16(int numClasses = 11, double dropout = 0.0) : base("VGG16")
        {
            if (dropout < 0 || dropout >= 1)
                throw new ArgumentException("Dropout musi być z zakresu [0, 1).");

            var layers = new List<(string, Module<Tensor, Tensor>)>();
            int inChannels = 3;
            int idx = 0;

            void AddBlock(int outChannels, int convCount)
            {
                for (int i = 0; i < convCount; i++)
                {
                    layers.Add(($"conv_{idx}", Conv2d(inChannels, outChannels, 3, padding: 1)));
                    layers.Add(($"bn_{idx}", BatchNorm2d(outChannels)));
                    layers.Add(($"relu_{idx}", ReLU()));
                    inChannels = outChannels;
                    idx++;
                }
                layers.Add(($"pool_{idx}", MaxPool2d(kernel_size: 2, stride: 2)));
            }

            AddBlock(64, 2);
            AddBlock(128, 2);
            AddBlock(256, 3);
            AddBlock(512, 3);
            AddBlock(512, 3);

            features = Sequential(layers);

            var clf = new List<(string, Module<Tensor, Tensor>)>
            {
                ("avgpool", AdaptiveAvgPool2d(new long[] { 1, 1 })),
                ("flatten", Flatten())
            };

            if (dropout > 0)
                clf.Add(("dropout", Dropout(dropout)));

            clf.Add(("fc1", Linear(512, 256)));
            clf.Add(("relu_fc1", ReLU()));

            if (dropout > 0)
                clf.Add(("dropout2", Dropout(dropout)));

            clf.Add(("fc2", Linear(256, numClasses)));
            classifier = Sequential(clf);

            RegisterComponents();
        }

        public override Tensor forward(Tensor input)
        {
            using var scope = NewDisposeScope();
            var x = features.forward(input);
            var output = classifier.forward(x);
            return scope.MoveToOuter(output);
        }
    }
}
