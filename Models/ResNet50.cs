using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using TorchSharp;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace Projekt___testowanie_i_optymalizacja.Models
{
    public class ResNet50 : Module<Tensor, Tensor>
    {
        private readonly Module<Tensor, Tensor> features;
        private readonly Module<Tensor, Tensor> classifier;

        private int inChannels = 64;

        public ResNet50(
            int numClasses = 11,
            double dropout = 0.0
        ) : base("ResNet50")
        {
            if (dropout < 0 || dropout >= 1)
                throw new ArgumentException(
                    "Dropout musi być z zakresu [0, 1)."
                );

            var modules =
                new List<(string, Module<Tensor, Tensor>)>();

            // Warstwa początkowa
            modules.Add(("conv1", Conv2d(
                3, 64, 7,
                stride: 2,
                padding: 3,
                bias: false)));

            modules.Add(("bn1", BatchNorm2d(64)));
            modules.Add(("relu1", ReLU()));

            modules.Add(("maxpool", MaxPool2d(
                kernel_size: 3,
                stride: 2,
                padding: 1)));

            // Cztery warstwy ResNet50
            MakeLayer(modules, 64, 3, 1, "layer1");
            MakeLayer(modules, 128, 4, 2, "layer2");
            MakeLayer(modules, 256, 6, 2, "layer3");
            MakeLayer(modules, 512, 3, 2, "layer4");

            features = Sequential(modules);

            // Klasyfikator z opcjonalnym Dropout
            var classifierModules =
                new List<(string, Module<Tensor, Tensor>)>();

            classifierModules.Add((
                "avgpool",
                AdaptiveAvgPool2d(new long[] { 1, 1 })
            ));

            classifierModules.Add(("flatten", Flatten()));

            if (dropout > 0)
            {
                classifierModules.Add((
                    "dropout",
                    Dropout(dropout)
                ));
            }

            classifierModules.Add((
                "fc",
                Linear(512 * 4, numClasses)
            ));

            classifier = Sequential(classifierModules);

            RegisterComponents();
        }

        private void MakeLayer(
            List<(string, Module<Tensor, Tensor>)> modules,
            int planes,
            int blocks,
            int stride,
            string name)
        {
            modules.Add((
                $"{name}_0",
                new BottleneckBlock(
                    inChannels,
                    planes,
                    stride
                )
            ));

            inChannels = planes * BottleneckBlock.Expansion;

            for (int i = 1; i < blocks; i++)
            {
                modules.Add((
                    $"{name}_{i}",
                    new BottleneckBlock(
                        inChannels,
                        planes,
                        1
                    )
                ));
            }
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