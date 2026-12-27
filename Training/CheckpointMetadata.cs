using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace Projekt___testowanie_i_optymalizacja.Training
{
    public class CheckpointMetadata
    {
        public int Epoch { get; set; }

        public string ExperimentName { get; set; } = "";

        public string Architecture { get; set; } = "";

        public int BatchSize { get; set; }

        public int ImageSize { get; set; }

        public double LearningRate { get; set; }

        public string Optimizer { get; set; } = "Adam";

        public double Momentum { get; set; } = 0.9;

        public double WeightDecay { get; set; } = 0.0001;

        public bool Normalize { get; set; }

        public bool Augmentation { get; set; }

        public double Dropout { get; set; }

        public int Seed { get; set; }

        public string DataVersion { get; set; } = "v1";

        public double ValidationAccuracy { get; set; }

        public bool TransferLearning { get; set; }

        public int NumClasses { get; set; } = 11;

        public string Device { get; set; } = "CPU";

        public int Epochs { get; set; }

        public DateTime SavedAt { get; set; }
        public ulong RandomState { get; set; }
    }
}
