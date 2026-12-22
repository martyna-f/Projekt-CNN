using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using Projekt___testowanie_i_optymalizacja.Data;
using Projekt___testowanie_i_optymalizacja.Models;
using TorchSharp;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace Projekt___testowanie_i_optymalizacja.Training
{
    public class ResNetTrainer
    {
        private readonly ResNet50 model;
        private readonly FoodBatchLoader batchLoader;
        private readonly torch.optim.Optimizer optimizer;
        private readonly Loss<Tensor, Tensor, Tensor> criterion;

        private readonly int batchSize;
        private readonly int imageSize;

        public ResNetTrainer(
            ResNet50 model,
            FoodBatchLoader batchLoader,
            int batchSize = 2,
            int imageSize = 64,
            double learningRate = 0.001)
        {
            this.model = model;
            this.batchLoader = batchLoader;
            this.batchSize = batchSize;
            this.imageSize = imageSize;

            optimizer = torch.optim.Adam(
                model.parameters(),
                lr: learningRate
            );

            criterion = CrossEntropyLoss();
        }

        public float TrainOneBatch(
            System.Collections.Generic.List<FoodSample> samples)
        {
            model.train();

            using var scope = torch.NewDisposeScope();

            var batch = batchLoader.LoadBatch(
                samples,
                startIndex: 0,
                batchSize: batchSize,
                imageSize: imageSize,
                normalize: false
            );

            using var images = batch.Images;
            using var labels = batch.Labels;

            optimizer.zero_grad();

            using var predictions = model.forward(images);

            using var loss = criterion.call(
                predictions,
                labels
            );

            loss.backward();

            optimizer.step();

            return loss.ToSingle();

        }
    }
}

