using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace Projekt___testowanie_i_optymalizacja.Training
{
    public class SerializableRandom
    {
        private ulong state;

        public SerializableRandom(int seed)
        {
            state = (ulong)(uint)seed;

            if (state == 0)
                state = 1;
        }

        public ulong State
        {
            get => state;
            set => state = value == 0 ? 1 : value;
        }

        private ulong NextUInt64()
        {
            ulong x = state;

            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;

            state = x;

            return x * 2685821657736338717UL;
        }

        public int Next(int maxValue)
        {
            if (maxValue <= 0)
                throw new ArgumentOutOfRangeException(
                    nameof(maxValue));

            return (int)(NextUInt64() % (uint)maxValue);
        }

        public double NextDouble()
        {
            return (NextUInt64() >> 11) *
                   (1.0 / (1UL << 53));
        }
    }
}
