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
    public class BottleneckBlock : Module<Tensor, Tensor>
    {
        private readonly Module<Tensor, Tensor> conv1;
        private readonly Module<Tensor, Tensor> bn1;
        private readonly Module<Tensor, Tensor> conv2;
        private readonly Module<Tensor, Tensor> bn2;
        private readonly Module<Tensor, Tensor> conv3;
        private readonly Module<Tensor, Tensor> bn3;

        private readonly Module<Tensor, Tensor> relu;
        private readonly Module<Tensor, Tensor>? downsample;

        public const int Expansion = 4;

        public BottleneckBlock(
            int inChannels,
            int planes,
            int stride = 1
        ) : base("BottleneckBlock")
        {
            conv1 = Conv2d(
                inChannels, planes, 1, bias: false);

            bn1 = BatchNorm2d(planes);

            conv2 = Conv2d(
                planes, planes, 3,
                stride: stride,
                padding: 1,
                bias: false);

            bn2 = BatchNorm2d(planes);

            conv3 = Conv2d(
                planes, planes * Expansion, 1,
                bias: false);

            bn3 = BatchNorm2d(planes * Expansion);

            relu = ReLU();

            if (stride != 1 ||
                inChannels != planes * Expansion)
            {
                downsample = Sequential(
                    ("conv", Conv2d(
                        inChannels,
                        planes * Expansion,
                        1,
                        stride: stride,
                        bias: false)),
                    ("bn", BatchNorm2d(
                        planes * Expansion))
                );
            }

            RegisterComponents();
        }

        public override Tensor forward(Tensor input)
        {
            using var scope = NewDisposeScope();

            Tensor identity = input;

            if (downsample != null)
            {
                identity = downsample.forward(input);
            }

            var x = conv1.forward(input);
            x = bn1.forward(x);
            x = relu.forward(x);

            x = conv2.forward(x);
            x = bn2.forward(x);
            x = relu.forward(x);

            x = conv3.forward(x);
            x = bn3.forward(x);

            x = x + identity;

            var output = relu.forward(x);

            return scope.MoveToOuter(output);
        }
    }
}
