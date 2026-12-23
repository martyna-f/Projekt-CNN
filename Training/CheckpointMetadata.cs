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

        public bool Normalize { get; set; }

        public bool Augmentation { get; set; }

        public double Dropout { get; set; }

        public int Seed { get; set; }
    }
}
