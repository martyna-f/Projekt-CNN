using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace Projekt___testowanie_i_optymalizacja.Experiments
{
    public class ExperimentConfig
    {
        public string ExperimentName { get; set; } = "experiment";

        public string Architecture { get; set; } = "ResNet50";

        public string Device { get; set; } = "CPU";

        public int BatchSize { get; set; } = 1;

        public int ImageSize { get; set; } = 64;

        public int Epochs { get; set; } = 2;

        public double LearningRate { get; set; } = 0.001;

        public bool Normalize { get; set; } = false;

        public bool Augmentation { get; set; } = false;

        public double Dropout { get; set; } = 0.0;

        public bool TransferLearning { get; set; } = false;
    }
}
