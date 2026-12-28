using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace Projekt___testowanie_i_optymalizacja.Models
{
    public class MobileNet : Module<Tensor, Tensor>
    {
        private readonly Module<Tensor, Tensor> features;
        private readonly Module<Tensor, Tensor> classifier;

        public MobileNet(int numClasses = 11, double dropout = 0.0) : base("MobileNet")
        {
            if (dropout < 0 || dropout >= 1)
                throw new ArgumentException("Dropout musi być z zakresu [0, 1).");

            var layers = new List<(string, Module<Tensor, Tensor>)>
            {
                ("conv_init", Conv2d(3, 32, 3, stride: 2L, padding: 1L, bias: false)),
                ("bn_init", BatchNorm2d(32)),
                ("relu_init", ReLU())
            };

            (int outC, int stride)[] cfg =
            {
                (64, 1),
                (128, 2), (128, 1),
                (256, 2), (256, 1),
                (512, 2), (512, 1), (512, 1),
                (1024, 2), (1024, 1)
            };

            int inC = 32;
            for (int i = 0; i < cfg.Length; i++)
            {
                var (outC, stride) = cfg[i];
                // Depthwise
                layers.Add(($"dw_conv_{i}", Conv2d(inC, inC, 3, stride: (long)stride, padding: 1L, groups: inC, bias: false)));
                layers.Add(($"dw_bn_{i}", BatchNorm2d(inC)));
                layers.Add(($"dw_relu_{i}", ReLU()));
                // Pointwise
                layers.Add(($"pw_conv_{i}", Conv2d(inC, outC, 1, stride: 1L, padding: 0L, bias: false)));
                layers.Add(($"pw_bn_{i}", BatchNorm2d(outC)));
                layers.Add(($"pw_relu_{i}", ReLU()));
                inC = outC;
            }

            features = Sequential(layers);

            var clf = new List<(string, Module<Tensor, Tensor>)>
            {
                ("avgpool", AdaptiveAvgPool2d(new long[] { 1, 1 })),
                ("flatten", Flatten())
            };

            if (dropout > 0)
                clf.Add(("dropout", Dropout(dropout)));

            clf.Add(("fc", Linear(1024, numClasses)));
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
